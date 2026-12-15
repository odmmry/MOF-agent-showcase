"""Fixed-C1 stable-graph refit and exposed-test engineering audit, never a new blind test."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_migration import check_protocol, gate_results, numeric_model_hash, runtime_parity_passed
from scripts.benchmark_mof_pu import metrics, threshold_for_u_budget

ORIGINAL = ROOT / "reports/2026-11-10/mof-pu-matched-v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def inputs(args):
    protocol = json.loads(args.protocol.read_text())
    check_protocol(protocol)
    for key, path in [("manifest_sha256", args.data / "manifest.json"),
                      ("original_protocol_sha256", ORIGINAL / "frozen_protocol.json"),
                      ("original_selection_sha256", ORIGINAL / "validation_selection.json"),
                      ("original_test_predictions_sha256", ORIGINAL / "test_predictions.json"),
                      ("original_runtime_metadata_sha256", ORIGINAL / "runtime_metadata.json")]:
        if sha(path) != protocol[key]:
            raise ValueError("Original frozen input changed: " + key)
    manifest = json.loads((args.data / "manifest.json").read_text())
    for key, name in [("original_features_sha256", "features.json"),
                      ("original_baseline_predictions_sha256", "legacy_predictions.json")]:
        if sha(args.original_features / name) != protocol[key]:
            raise ValueError("Original cache changed: " + name)
    original_features = json.loads((args.original_features / "features.json").read_text())
    original_baseline = json.loads((args.original_features / "legacy_predictions.json").read_text())
    cache = json.loads((args.features / "features.json").read_text())
    baseline = json.loads((args.features / "legacy_predictions.json").read_text())
    for item in [cache, baseline]:
        if (item["manifest_sha256"] != protocol["manifest_sha256"] or item.get("graph_policy") != "stable-v1" or
                item.get("reference_normalization") != protocol["reference_normalization"]):
            raise ValueError("Stable cache manifest/policy/normalization mismatch")
    if baseline.get("status") != "complete":
        raise ValueError("Stable ensemble cache is not complete")
    if (baseline.get("model_assets_sha256") != original_baseline["model_assets_sha256"] or
            cache["feature_names"] != original_features["feature_names"]):
        raise ValueError("Migration changed the pretrained backbone or base descriptor layout")
    if cache["feature_schema_sha256"] != feature_schema_hash(cache["feature_names"]):
        raise ValueError("Stable descriptor schema mismatch")
    records = {r["id"]: r for r in manifest["records"]}
    if (len(records) != len(manifest["records"]) or len(cache["records"]) != len(records) or
            {r["id"] for r in cache["records"]} != set(records)):
        raise ValueError("Missing or duplicate manifest/cache identities")
    groups = {split: {r["group_id"] for r in records.values() if r["split"] == split}
              for split in ["train", "validation", "test"]}
    if any(groups[a] & groups[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise ValueError("Group leakage")
    features = {r["id"]: r for r in cache["records"] if r["status"] == "success"}
    scores = {r["id"]: r for r in baseline["predictions"]}
    if len(scores) != len(baseline["predictions"]) or set(features) != set(scores):
        raise ValueError("Stable feature/ensemble coverage mismatch")
    ordered = sorted(features)
    for name in ordered:
        if features[name]["cif_sha256"] != records[name]["cif_sha256"] or scores[name]["bag"] != 100:
            raise ValueError("CIF hash or 100-model coverage mismatch")
        if (sha(args.data / "cifs" / (name + ".cif")) != records[name]["cif_sha256"] or
                sha(args.features / "normalized-cifs" / (name + ".cif")) != features[name]["tool_cif_sha256"] or
                sha(args.features / "graphs" / (name + ".pickle")) != features[name]["graph_sha256"]):
            raise ValueError("Cached source/normalized CIF or graph changed: " + name)
        component = np.asarray(scores[name]["model_scores"], dtype=float)
        if (component.shape != (100,) or not np.isfinite(component).all() or (component < 0).any() or
                (component > 1).any() or abs(component.mean() - scores[name]["CLscore"]) > 1e-6 or
                abs(component.std() - scores[name]["ensemble_std"]) > 1e-6):
            raise ValueError("Incomplete or inconsistent stable 100-model scores: " + name)
    x = np.asarray([features[name]["features"] for name in ordered], dtype=float)
    legacy = np.asarray([[scores[name]["CLscore"], scores[name]["ensemble_std"]] for name in ordered], dtype=float)
    if x.ndim != 2 or x.shape[1] != len(cache["feature_names"]) or not np.isfinite(x).all() or not np.isfinite(legacy).all():
        raise ValueError("Nonfinite or wrong-dimensional stable inputs")
    x = np.column_stack([x, np.round(legacy, protocol["legacy_feature_decimal_places"])])
    names = cache["feature_names"] + ["legacy_CLscore", "legacy_ensemble_std"]
    return protocol, manifest, records, ordered, x, cache, baseline, names


def fit(args):
    protocol, manifest, records, ordered, x, cache, baseline, names = inputs(args)
    selection = json.loads((ORIGINAL / "validation_selection.json").read_text())
    if selection["selected"]["model"] != "logistic_C1.0" or selection["selected"]["legacy_weight"] != 0:
        raise ValueError("This migration only reconstructs the previously selected C1/no-blend configuration")
    train = np.array([i for i, name in enumerate(ordered) if records[name]["split"] == "train"])
    validation = np.array([i for i, name in enumerate(ordered) if records[name]["split"] == "validation"])
    yt = np.array([records[ordered[i]]["observed_label"] for i in train])
    yv = np.array([records[ordered[i]]["observed_label"] for i in validation])
    if set(yt) != {0, 1} or set(yv) != {0, 1}:
        raise ValueError("Both observed source labels required in training/validation")
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "fit_protocol.json", dict(protocol,
         configuration_sha256=sha(args.protocol), features_sha256=sha(args.features / "features.json"),
         stable_predictions_sha256=sha(args.features / "legacy_predictions.json"),
         backbone_assets_sha256=baseline["model_assets_sha256"], model_feature_names=names,
         runtime_parity_protocol_sha256=sha(args.parity_protocol),
         program_sha256=sha(__file__),
         original_scope_limits=json.loads((ORIGINAL / "frozen_protocol.json").read_text())["scope_limits"],
         normalization_limit="Species ordering/wrapping is not proof of atom-permutation or cell-setting invariance",
         test_scope="Already exposed V2 identities; no new blind-test claim"))
    parameters = {k: v for k, v in protocol["model"].items() if k != "kind"}
    model = make_pipeline(StandardScaler(), LogisticRegression(**parameters, random_state=protocol["seed"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x[train], yt)
    if max(model.steps[-1][1].n_iter_) >= parameters["max_iter"]:
        raise ValueError("Fixed logistic fit did not converge; do not change settings based on exposed test")
    threshold = threshold_for_u_budget(yv, model.predict_proba(x[validation])[:, 1], protocol["validation_U_selection_budget"])
    baseline_by_id = {r["id"]: r for r in baseline["predictions"]}
    stable_validation = np.array([baseline_by_id[ordered[i]]["CLscore"] for i in validation])
    stable_threshold = threshold_for_u_budget(yv, stable_validation, protocol["validation_U_selection_budget"])
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    scale[scale < 1e-12] = 1.0
    train_scaled = (x[train] - mean) / scale
    distances = NearestNeighbors(n_neighbors=6).fit(train_scaled).kneighbors(train_scaled)[0][:, 1:6]
    domain_threshold = float(np.quantile(distances.mean(axis=1) / np.sqrt(x.shape[1]), .95))
    np.savez_compressed(args.output / "domain.npz", mean=mean, scale=scale, train_scaled=train_scaled)
    joblib.dump(model, args.output / "model.joblib")
    # Saved before any prediction on test rows or reading the old test JSON.
    dump(args.output / "frozen_fit.json", {"fit_protocol_sha256": sha(args.output / "fit_protocol.json"),
         "model_sha256": sha(args.output / "model.joblib"), "domain_sha256": sha(args.output / "domain.npz"),
         "validation_threshold": threshold, "domain_threshold": domain_threshold,
         "stable_baseline_validation_threshold": stable_threshold,
         "training_n": len(train), "validation_n": len(validation),
         "validation_metrics": metrics(yv, model.predict_proba(x[validation])[:, 1], threshold),
         "warnings": [str(w.message) for w in caught], "test_predictions_computed": False})
    print("MOF_PU_STABLE_FIT:" + json.dumps(json.loads((args.output / "frozen_fit.json").read_text())), flush=True)


def checked_fit(args):
    protocol = json.loads((args.output / "fit_protocol.json").read_text())
    frozen = json.loads((args.output / "frozen_fit.json").read_text())
    if (frozen["fit_protocol_sha256"] != sha(args.output / "fit_protocol.json") or
            frozen["model_sha256"] != sha(args.output / "model.joblib") or
            frozen["domain_sha256"] != sha(args.output / "domain.npz") or
            protocol["configuration_sha256"] != sha(args.protocol) or
            protocol["runtime_parity_protocol_sha256"] != sha(args.parity_protocol) or
            protocol["features_sha256"] != sha(args.features / "features.json") or
            protocol["stable_predictions_sha256"] != sha(args.features / "legacy_predictions.json")):
        raise ValueError("Frozen fit or cache changed before evaluation/export")
    return protocol, frozen


def evaluate(args):
    if (args.output / "test_metrics.json").exists():
        raise FileExistsError("Exposed-test audit already exists; previous evidence is never overwritten")
    configuration, manifest, records, ordered, x, cache, baseline, names = inputs(args)
    protocol, frozen = checked_fit(args)
    model = joblib.load(args.output / "model.joblib")
    test = [i for i, name in enumerate(ordered) if records[name]["split"] == "test"]
    y = np.array([records[ordered[i]]["observed_label"] for i in test])
    pred = model.predict_proba(x[test])[:, 1]
    prior = {r["id"]: r for r in json.loads((ORIGINAL / "test_predictions.json").read_text())}
    common = np.array([j for j, i in enumerate(test) if ordered[i] in prior])
    if not len(common):
        raise ValueError("No common exposed-test cases")
    for j in common:
        row, old = records[ordered[test[j]]], prior[ordered[test[j]]]
        if row["observed_label"] != old["observed_label"] or row["group_id"] != old["group_id"]:
            raise ValueError("Original exposed-test labels/groups changed")
    old_score = np.array([prior[ordered[test[j]]]["legacy_CLscore"] for j in common])
    old_pu = np.array([prior[ordered[test[j]]]["new_PU_reference"] for j in common])
    stable_scores = {r["id"]: r["CLscore"] for r in baseline["predictions"]}
    old_selection = json.loads((ORIGINAL / "validation_selection.json").read_text())
    counts = {label: sum(r["split"] == "test" and r["observed_label"] == label for r in records.values()) for label in [0, 1]}
    with np.load(args.output / "domain.npz", allow_pickle=False) as domain:
        distances = []
        for vector in x[test]:
            query = (vector - domain["mean"]) / domain["scale"]
            ds = np.sqrt(np.mean((domain["train_scaled"] - query) ** 2, axis=1))
            distances.append(float(np.partition(ds, 4)[:5].mean()))
    distances = np.array(distances)
    eligible = distances <= frozen["domain_threshold"]
    groups = np.array([records[ordered[test[j]]]["group_id"] for j in common])
    unique = sorted(set(groups)); positions = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(protocol["seed"]); deltas = []
    for _ in range(protocol["bootstrap_groups"]):
        sample = np.concatenate([positions[g] for g in rng.choice(unique, len(unique), replace=True)])
        if len(set(y[common][sample])) == 2:
            deltas.append(roc_auc_score(y[common][sample], pred[common][sample]) - roc_auc_score(y[common][sample], old_score[sample]))
    report = {"scope": protocol["test_scope"], "fit_sha256": sha(args.output / "frozen_fit.json"),
        "comparison": {"original_baseline": metrics(y[common], old_score, old_selection["baseline_validation"]["threshold"]),
            "original_PU": metrics(y[common], old_pu, old_selection["selected"]["metrics"]["threshold"]),
            "stable_PU": metrics(y[common], pred[common], frozen["validation_threshold"]),
            "stable_baseline": metrics(y[common], np.array([stable_scores[ordered[test[j]]] for j in common]),
                frozen["stable_baseline_validation_threshold"])},
        "all_scored_test": metrics(y, pred, frozen["validation_threshold"], counts[1], counts[0]),
        "paired_group_AUC_gain_over_original": {"CI95": np.quantile(deltas, [.025, .975]).tolist(),
            "valid_resamples": len(deltas), "groups": len(unique)},
        "coverage": {"drawn_test": counts[0] + counts[1], "scored_test": len(test), "common_test": len(common),
            "original_scored_test": len(prior), "common_test_fraction": len(common) / len(prior),
            "P_domain_all_drawn": float(((y == 1) & eligible).sum() / counts[1]),
            "U_domain_all_drawn": float(((y == 0) & eligible).sum() / counts[0]),
            "P_effective_selected_recall_all_drawn": float(((y == 1) & eligible & (pred >= frozen["validation_threshold"])).sum() / counts[1])},
        "failures": [dict(id=r["id"], split=r["split"], observed_label=r["observed_label"])
                     for r in records.values() if r["id"] not in ordered],
        "limits": configuration["constraints"] + protocol["original_scope_limits"] + [protocol["normalization_limit"]]}
    subgroup = {}
    for metals in sorted({tuple(records[ordered[test[j]]]["metals"]) for j in common}):
        positions_metal = np.array([k for k, j in enumerate(common) if tuple(records[ordered[test[j]]]["metals"]) == metals])
        labels = y[common][positions_metal]
        if (labels == 0).sum() >= 10 and (labels == 1).sum() >= 10:
            subgroup[",".join(metals)] = {
                "original_baseline": metrics(labels, old_score[positions_metal], old_selection["baseline_validation"]["threshold"]),
                "original_PU": metrics(labels, old_pu[positions_metal], old_selection["selected"]["metrics"]["threshold"]),
                "stable_PU": metrics(labels, pred[common][positions_metal], frozen["validation_threshold"])}
    report["common_metal_subgroups_min10_each_source"] = subgroup
    report["gates"] = gate_results(report)
    report["status"] = "success" if all(g["passed"] for g in report["gates"].values()) else "failed"
    dump(args.output / "test_predictions.json", [dict(id=ordered[i], observed_label=int(y[j]), group_id=records[ordered[i]]["group_id"],
         stable_PU_score=float(pred[j]), domain_distance=float(distances[j]), out_of_domain=not bool(eligible[j])) for j, i in enumerate(test)])
    dump(args.output / "test_metrics.json", report)
    print("MOF_PU_STABLE_AUDIT:" + json.dumps(report, allow_nan=False), flush=True)


def export(args):
    configuration, manifest, records, ordered, x, cache, baseline, names = inputs(args)
    protocol, frozen = checked_fit(args)
    report = json.loads((args.output / "test_metrics.json").read_text())
    if (report["fit_sha256"] != sha(args.output / "frozen_fit.json") or report["gates"] != gate_results(report) or
            not all(g["passed"] for g in gate_results(report).values())):
        raise ValueError("Stable deployment gates failed or audit binding changed")
    model = joblib.load(args.output / "model.joblib")
    scaler, classifier = model.steps[0][1], model.steps[-1][1]
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected source-label orientation")
    numeric = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "coef": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0])}
    destination = args.deploy_output
    if destination is None:
        raise ValueError("export requires --deploy-output (new directory)")
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.output / "domain.npz", destination / "domain.npz")
    shutil.copyfile(args.protocol, destination / "migration_protocol.json")
    proof = {"protocol_sha256": sha(args.protocol), "manifest_sha256": protocol["manifest_sha256"],
             "numeric_model_sha256": numeric_model_hash(numeric), "domain_sha256": sha(destination / "domain.npz"),
             "domain_threshold": frozen["domain_threshold"], "validation_threshold": frozen["validation_threshold"],
             "backbone_assets_sha256": protocol["backbone_assets_sha256"],
             "runtime_parity_protocol_sha256": protocol["runtime_parity_protocol_sha256"],
             "evaluation": report, "source_evaluation_sha256": sha(args.output / "test_metrics.json")}
    dump(destination / "migration_proof.json", proof)
    if args.parity_report:
        parity = json.loads(args.parity_report.read_text())
        parity_protocol = json.loads(args.parity_protocol.read_text())
        if (not runtime_parity_passed(parity, parity_protocol, report["coverage"]["scored_test"]) or
                parity["numeric_model_sha256"] != numeric_model_hash(numeric) or
                parity["domain_sha256"] != sha(destination / "domain.npz") or
                parity["backbone_assets_sha256"] != protocol["backbone_assets_sha256"]):
            raise ValueError("Deployment parity failed; partial export retained without metadata")
        shutil.copyfile(args.parity_report, destination / "runtime_parity.json")
        shutil.copyfile(args.parity_protocol, destination / "parity_protocol.json")
    metadata = {"schema_version": 1, "diagnostic_only": not bool(args.parity_report), "experimental_probability": False,
        "graph_policy": "stable-v1", "reference_normalization": protocol["reference_normalization"],
        "base_feature_names": cache["feature_names"], "base_feature_schema_sha256": cache["feature_schema_sha256"],
        "model_feature_names": names, "include_legacy_features": True, "legacy_feature_decimal_places": 5,
        "manifest_sha256": protocol["manifest_sha256"], "legacy_weight": 0.0, "model_type": "logistic", "logistic": numeric,
        "domain_threshold": frozen["domain_threshold"], "validation_threshold": frozen["validation_threshold"],
        "backbone_assets_sha256": protocol["backbone_assets_sha256"], "domain_method": protocol["domain_method"],
        "model_files": [], "test_metrics": report, "validation_scope": "QMOF DFT-relaxed P/U source; stable-v1 engineering refit, exposed V2 test audit",
        "limitations": report["limits"], "export_program_sha256": sha(__file__),
        "graph_validation": {"profile": protocol["protocol_version"], "proof_file": "migration_proof.json", "protocol_file": "migration_protocol.json"},
        "resources_sha256": {p.name: sha(p) for p in destination.iterdir() if p.is_file()}}
    dump(destination / "metadata.json", metadata)
    print("MOF_PU_STABLE_EXPORT:" + json.dumps({"metadata_sha256": sha(destination / "metadata.json"), "output": str(destination)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate", "export"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--original-features", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/pu_stable_migration_v1.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deploy-output", type=Path)
    parser.add_argument("--parity-protocol", type=Path, default=ROOT / "configs/pu_stable_runtime_parity_v1.json")
    parser.add_argument("--parity-report", type=Path, help="Absent: diagnostic staging only. Present: require frozen raw-CIF/numeric parity before deployment")
    args = parser.parse_args()
    {"fit": fit, "evaluate": evaluate, "export": export}[args.stage](args)


if __name__ == "__main__":
    main()
