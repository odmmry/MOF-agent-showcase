"""Fixed raw-source P/U study: develop first, freeze, then evaluate the reserved population."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_reference import PuReference
from scripts.benchmark_mof_pu import metrics, threshold_for_u_budget
from scripts.calibrate_pu_raw_domain import leave_identity_out_distances

FROZEN = ROOT / "reports/2026-11-15/pu-raw-multisource-v4"
PRIMARY = "pooled_graph_plus_legacy"
MODELS = [PRIMARY, "pooled_graph_only", "composition_density_only"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def checked_manifest(path, expected_hash, role):
    if sha(path) != expected_hash:
        raise ValueError("Frozen " + role + " manifest changed")
    manifest = load(path)
    splits = {row["split"] for row in manifest["records"]}
    if manifest.get("role") != role or splits != ({"train", "validation"} if role == "development" else {"test"}):
        raise ValueError("Wrong data role; development must not contain holdout rows")
    return manifest


def scalar_ensemble(row):
    values = np.asarray(row["model_scores"], dtype=np.float64)
    cached = np.asarray([row["CLscore"], row["ensemble_std"]], dtype=np.float64)
    if (row.get("bag") != 100 or values.shape != (100,) or not np.isfinite(values).all() or
            (values < 0).any() or (values > 1).any() or not np.isfinite(cached).all()):
        raise ValueError("Complete finite 100-model scalar scores required")
    # New primary contract and original CLscore use float64 scalar aggregation.
    # The existing P/U reference has a separate float32 input convention below.
    # Keep and check the original cache; never overwrite its aggregate.
    aggregate = np.array([values.mean(), values.std()])
    if np.max(np.abs(aggregate - cached)) > 1e-6:
        raise ValueError("Cached aggregate contradicts the individual model scores")
    return aggregate


def reference_ensemble(row):
    scalar_ensemble(row)  # Validate all original scalars before any narrowing.
    values = np.asarray(row["model_scores"], dtype=np.float32)
    return np.array([float(values.mean()), float(values.std())])


def numeric_predict(model, features):
    x = np.asarray(features, dtype=float)
    mean, scale, coef = (np.asarray(model[key], dtype=float) for key in ["mean", "scale", "coef"])
    if (x.ndim != 2 or mean.shape != (x.shape[1],) or scale.shape != mean.shape or coef.shape != mean.shape or
            not all(np.isfinite(value).all() for value in [x, mean, scale, coef]) or not (scale > 0).all() or
            not np.isfinite(model["intercept"])):
        raise ValueError("Invalid numeric logistic model/input")
    with np.errstate(over="ignore", invalid="ignore"):
        z = ((x - mean) / scale) @ coef + model["intercept"]
    if not np.isfinite(z).all():
        raise ValueError("Logistic decision overflow")
    exp = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + exp), exp / (1 + exp))


def fit_numeric(features, labels, parameters):
    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-12] = 1.
    model = LogisticRegression(**parameters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit((features - mean) / scale, labels)
    if model.n_iter_.max() >= parameters["max_iter"]:
        raise ValueError("Fixed logistic fit did not converge; no test-driven parameter replacement")
    numeric = {"mean": mean.tolist(), "scale": scale.tolist(), "coef": model.coef_[0].tolist(),
               "intercept": float(model.intercept_[0])}
    expected = model.predict_proba((features - mean) / scale)[:, 1]
    delta = float(np.max(np.abs(numeric_predict(numeric, features) - expected)))
    if delta > 1e-12:
        raise ValueError("Numeric export differs from fitted logistic model")
    return numeric, {"iterations": model.n_iter_.tolist(), "training_export_max_difference": delta,
                     "warnings": [str(item.message) for item in caught]}


def domain_distances(features, domain):
    with np.errstate(over="ignore", invalid="ignore"):
        query = (features - domain["mean"]) / domain["scale"]
    if not np.isfinite(query).all():
        raise ValueError("Nonfinite domain input")
    distance = NearestNeighbors(n_neighbors=5, n_jobs=1).fit(domain["train_scaled"]).kneighbors(query)[0].mean(axis=1)
    result = distance / np.sqrt(features.shape[1])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite domain distance")
    return result


def program_sources():
    paths = [Path(__file__).resolve(), ROOT / "mof_agent/pu_reference.py", ROOT / "mof_agent/pu_migration.py",
             ROOT / "mof_agent/pu_features.py", ROOT / "scripts/benchmark_mof_pu.py",
             ROOT / "scripts/calibrate_pu_raw_domain.py"]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def inputs(args, role):
    if args.protocol.read_bytes() != (FROZEN / "fit_protocol_before_cache.json").read_bytes():
        raise ValueError("Fit configuration differs from pre-cache frozen protocol")
    protocol = load(args.protocol)
    data_protocol = load(FROZEN / "protocol_before_preparation.json")
    if (protocol["data_protocol_sha256"] != sha(FROZEN / "protocol_before_preparation.json") or
            protocol["version"] != "raw-multisource-v4-fixed-fit" or protocol["primary"] != PRIMARY):
        raise ValueError("Wrong raw study protocol or primary")
    manifest = checked_manifest(args.data / "manifest.json", protocol[role + "_manifest_sha256"], role)
    if (manifest["parent_manifest_sha256"] != protocol["population_manifest_sha256"] or
            manifest["protocol_sha256"] != protocol["data_protocol_sha256"]):
        raise ValueError("Partition parent/protocol changed")
    reference = PuReference(args.reference)
    if reference.metadata_sha256 != protocol["reference_metadata_sha256"]:
        raise ValueError("Fixed qualified reference identity changed")
    cache, baseline = (load(args.features / name) for name in ["features.json", "legacy_predictions.json"])
    for item in [cache, baseline]:
        if (item["manifest_sha256"] != sha(args.data / "manifest.json") or
                item.get("graph_policy") != protocol["graph_policy"] or
                item.get("reference_normalization") != protocol["reference_normalization"]):
            raise ValueError("Wrong cache role/manifest/graph/normalization")
    if baseline["status"] != "complete" or baseline["model_assets_sha256"] != reference.metadata["backbone_assets_sha256"]:
        raise ValueError("Incomplete cache or changed 100-model backbone")
    names = cache["feature_names"]
    if (names != reference.metadata["base_feature_names"] or len(names) != 268 or
            feature_schema_hash(names) != cache["feature_schema_sha256"]):
        raise ValueError("Wrong pooled descriptor schema")
    source = {row["id"]: row for row in manifest["records"]}
    features = {row["id"]: row for row in cache["records"]}
    scores = {row["id"]: row for row in baseline["predictions"]}
    success = {name for name, row in features.items() if row["status"] == "success"}
    if (len(source) != len(manifest["records"]) or len(features) != len(cache["records"]) or
            len(scores) != len(baseline["predictions"]) or set(features) != set(source) or set(scores) != success):
        raise ValueError("Duplicate/missing cache identities or score coverage")
    ids = sorted(success)
    aggregates, reference_aggregates, prior_aggregates = [], [], []
    for name in ids:
        feature, row = features[name], source[name]
        if (row["status"] != "success" or feature["cif_sha256"] != row["cif_sha256"] or
                sha(args.data / "cifs" / (name + ".cif")) != row["cif_sha256"] or
                sha(args.features / "normalized-cifs" / (name + ".cif")) != feature["tool_cif_sha256"] or
                sha(args.features / "graphs" / (name + ".pickle")) != feature["graph_sha256"]):
            raise ValueError("Wrong frozen CIF/normalized input/graph for " + name)
        aggregates.append(scalar_ensemble(scores[name]))
        reference_aggregates.append(reference_ensemble(scores[name]))
        prior_aggregates.append([scores[name]["CLscore"], scores[name]["ensemble_std"]])
    pooled = np.asarray([features[name]["features"] for name in ids], dtype=float)
    legacy = np.asarray(aggregates, dtype=float)
    reference_legacy = np.asarray(reference_aggregates, dtype=float)
    prior = np.asarray(prior_aggregates, dtype=float)
    if pooled.shape != (len(ids), len(names)) or not np.isfinite(pooled).all():
        raise ValueError("Nonfinite or malformed pooled inputs")
    decimals = protocol["legacy_feature_decimal_places"]
    matrices = {PRIMARY: np.column_stack([pooled, np.round(legacy, decimals)]), "pooled_graph_only": pooled,
                "fixed_reference_legacy": reference_legacy,
                "composition_density_only": pooled[:, [i for i, name in enumerate(names) if name.startswith("atom_mean_") or name in {"atom_density", "mass_density"}]]}
    if matrices["composition_density_only"].shape[1] != 94:
        raise ValueError("Composition/density ablation layout changed")
    diagnostics = {"method": "float64 aggregation of individual checkpoint scalars before fixed five-decimal quantization",
                   "method_scope": "New primary features and original CLscore comparator only; not the existing P/U reference",
                   "fixed_reference_method": "float32 contiguous scalar-array mean/std, matching the existing SynthPredictor P/U input path",
                   "max_cached_aggregate_difference": float(np.max(np.abs(legacy - prior))),
                   "fixed_reference_vs_cached_quantized_changed_IDs": [name for name, changed in zip(ids, (np.round(reference_legacy, decimals) != np.round(prior, decimals)).any(axis=1)) if changed],
                   "quantized_input_changed_IDs": [name for name, changed in zip(ids, (np.round(legacy, decimals) != np.round(prior, decimals)).any(axis=1)) if changed]}
    inventory = [{"id": name, "split": source[name]["split"], "observed_label": source[name]["observed_label"],
                  "status": features[name]["status"], "error": features[name].get("error")} for name in sorted(source)]
    return protocol, data_protocol, manifest, source, ids, matrices, pooled, legacy, reference, diagnostics, inventory


def source_predictions(reference, pooled, names, legacy):
    results = [reference.predict(features.tolist(), names, float(old[0]), float(old[1])) for features, old in zip(pooled, legacy)]
    return np.array([result["score"] for result in results]), np.array([result["applicability_domain"]["out_of_domain"] for result in results])


def fit(args):
    protocol, data_protocol, manifest, rows, ids, matrices, pooled, legacy, reference, diagnostics, inventory = inputs(args, "development")
    programs = program_sources()
    train = np.array([rows[name]["split"] == "train" for name in ids])
    val = ~train
    labels = np.array([rows[name]["observed_label"] for name in ids])
    if set(labels[train]) != {0, 1} or set(labels[val]) != {0, 1}:
        raise ValueError("Training/validation each require P and U")
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = {"data_protocol": data_protocol, "fit_configuration": protocol, "program_sha256": programs,
              "inputs_sha256": {str(path): sha(path) for path in [args.protocol, args.data / "manifest.json",
                                    args.features / "features.json", args.features / "legacy_predictions.json"]},
              "feature_names": reference.metadata["base_feature_names"], "scalar_aggregation": diagnostics,
              "versions": {name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn"]},
              "scope": "Fixed raw P/U development fit; reserved identities not loaded/predicted; no experimental success labels"}
    dump(args.output / "request.json", frozen)
    (args.output / "source").mkdir()
    for name in programs:
        path = args.output / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    models, thresholds, validation_scores, fit_checks = {}, {}, {}, {}
    for name in MODELS:
        models[name], fit_checks[name] = fit_numeric(matrices[name][train], labels[train], protocol["model"])
        validation_scores[name] = numeric_predict(models[name], matrices[name][val])
        thresholds[name] = threshold_for_u_budget(labels[val], validation_scores[name], protocol["validation_U_budget"])
    ref, ref_ood = source_predictions(reference, pooled[val], reference.metadata["base_feature_names"], matrices["fixed_reference_legacy"][val])
    validation_scores.update(fixed_reference=ref, original_CLscore=legacy[val, 0])
    for name in ["fixed_reference", "original_CLscore"]:
        thresholds[name] = threshold_for_u_budget(labels[val], validation_scores[name], protocol["validation_U_budget"])
    primary = models[PRIMARY]
    mean, scale = np.array(primary["mean"]), np.array(primary["scale"])
    standardized = (matrices[PRIMARY][train] - mean) / scale
    group_ids = np.array([rows[name]["group_id"] for name in ids])[train]
    distances = leave_identity_out_distances(standardized, group_ids, k=protocol["domain"]["neighbors"])
    cutoff = float(np.quantile(distances.mean(axis=1) / np.sqrt(standardized.shape[1]), protocol["domain"]["cutoff_quantile"]))
    np.savez_compressed(args.output / "domain.npz", mean=mean, scale=scale, train_scaled=standardized)
    dump(args.output / "models.json", models)
    with np.load(args.output / "domain.npz", allow_pickle=False) as data:
        domain = {name: data[name] for name in data.files}
    val_distance = domain_distances(matrices[PRIMARY][val], domain)
    validation_inventory = [row for row in manifest["records"] if row["split"] == "validation"]
    total_p = sum(row["observed_label"] == 1 for row in validation_inventory)
    total_u = len(validation_inventory) - total_p
    validation = {name: metrics(labels[val], scores, thresholds[name], total_p, total_u) for name, scores in validation_scores.items()}
    dump(args.output / "development_inventory.json", inventory)
    dump(args.output / "validation_predictions.json", [dict(id=name, observed_label=int(label),
         scores={key: float(values[index]) for key, values in validation_scores.items()},
         domain_distance=float(val_distance[index]), out_of_domain=bool(val_distance[index] > cutoff),
         reference_out_of_domain=bool(ref_ood[index]))
         for index, (name, label) in enumerate(zip(np.array(ids)[val], labels[val]))])
    if program_sources() != programs or any(sha(path) != expected for path, expected in frozen["inputs_sha256"].items()):
        raise RuntimeError("Fit program or development inputs changed during execution")
    freeze = {"request_sha256": sha(args.output / "request.json"), "model_sha256": sha(args.output / "models.json"),
              "domain_sha256": sha(args.output / "domain.npz"), "thresholds": thresholds, "domain_threshold": cutoff,
              "primary": PRIMARY, "training_scored": int(train.sum()), "validation_scored": int(val.sum()),
              "training_groups": len(set(group_ids)), "validation_metrics": validation, "fit_checks": fit_checks,
              "validation_domain_coverage": {"P": float((val_distance[labels[val] == 1] <= cutoff).sum() / total_p),
                                              "U": float((val_distance[labels[val] == 0] <= cutoff).sum() / total_u)},
              "diagnostic_only": True, "test_predictions_computed": False,
              "note": "No primary selection from ablations; no changed seed/threshold/domain after holdout"}
    dump(args.output / "frozen_fit.json", freeze)
    print("RAW_PU_FROZEN_FIT:" + json.dumps(freeze), flush=True)


def check_recorded_resources(root, record):
    required = {"frozen_fit.json", "models.json", "domain.npz", "request.json"}
    if set(record.get("resources_sha256", {})) != required:
        raise ValueError("Pre-holdout archive must bind fit, models, domain and request")
    for name, expected in record["resources_sha256"].items():
        if sha(root / name) != expected:
            raise ValueError("Pre-holdout recorded resource changed: " + name)


def checked_fit(root):
    # Created and committed after development, before reserved inference. In
    # particular this binds operating/domain cutoffs, not just coefficients.
    record = load(FROZEN / "fit_freeze_record_before_holdout.json")
    check_recorded_resources(root, record)
    freeze, request = load(root / "frozen_fit.json"), load(root / "request.json")
    for key, name in [("request_sha256", "request.json"), ("model_sha256", "models.json"), ("domain_sha256", "domain.npz")]:
        if sha(root / name) != freeze[key]:
            raise ValueError("Frozen fitted artifact changed: " + name)
    if request["program_sha256"] != program_sources() or any(sha(path) != value for path, value in request["inputs_sha256"].items()):
        raise ValueError("Fit code or frozen development inputs changed before evaluation")
    if freeze["primary"] != PRIMARY or freeze.get("test_predictions_computed") is not False or not freeze["diagnostic_only"]:
        raise ValueError("Not a frozen diagnostic development fit")
    return freeze, request


def gate_results(report, gates):
    coverage, operation = report["coverage"], report["primary_operation"]
    return {"enough_P": coverage["P_scored"] >= gates["minimum_P_scored"],
            "enough_U": coverage["U_scored"] >= gates["minimum_U_scored"],
            "enough_groups": report["paired_group_AUC_difference"]["groups"] >= gates["minimum_test_groups"],
            "P_domain_coverage": operation["P_domain_coverage_all_drawn"] >= gates["minimum_P_domain_coverage"],
            "U_domain_coverage": operation["U_domain_coverage_all_drawn"] >= gates["minimum_U_domain_coverage"],
            "P_selected_and_eligible": operation["P_selected_and_eligible_all_drawn"] >= gates["minimum_P_selected_and_eligible_fraction"],
            "U_selected_and_eligible": operation["U_selected_and_eligible_all_drawn"] <= gates["maximum_U_selected_and_eligible_fraction"],
            "source_AUC_improvement": report["paired_group_AUC_difference"]["CI95"][0] > gates["new_minus_fixed_reference_source_AUC_group_bootstrap_CI95_lower"]}


def evaluate(args):
    freeze, request = checked_fit(args.fit)
    protocol, data_protocol, manifest, rows, ids, matrices, pooled, legacy, reference, diagnostics, inventory = inputs(args, "holdout")
    if protocol != request["fit_configuration"] or data_protocol != request["data_protocol"]:
        raise ValueError("Evaluation protocol differs from frozen development fit")
    programs = program_sources()
    model_hashes = {name: sha(args.fit / name) for name in ["frozen_fit.json", "models.json", "domain.npz", "request.json"]}
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "evaluation_before_predictions.json", {"fit_resources_sha256": model_hashes,
         "program_sha256": programs, "holdout_manifest_sha256": sha(args.data / "manifest.json"),
         "holdout_features_sha256": sha(args.features / "features.json"),
         "holdout_predictions_sha256": sha(args.features / "legacy_predictions.json")})
    models = load(args.fit / "models.json")
    scores = {name: numeric_predict(models[name], matrices[name]) for name in MODELS}
    ref, ref_ood = source_predictions(reference, pooled, reference.metadata["base_feature_names"], matrices["fixed_reference_legacy"])
    scores.update(fixed_reference=ref, original_CLscore=legacy[:, 0])
    with np.load(args.fit / "domain.npz", allow_pickle=False) as data:
        domain = {name: data[name] for name in data.files}
    distances = domain_distances(matrices[PRIMARY], domain)
    eligible = distances <= freeze["domain_threshold"]
    labels = np.array([rows[name]["observed_label"] for name in ids])
    total_p = sum(row["observed_label"] == 1 for row in manifest["records"])
    total_u = len(manifest["records"]) - total_p
    p, u = labels == 1, labels == 0
    selected = scores[PRIMARY] >= freeze["thresholds"][PRIMARY]
    groups = np.array([rows[name]["group_id"] for name in ids])
    indices = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
    rng, differences = np.random.default_rng(protocol["bootstrap_seed"]), []
    for _ in range(protocol["bootstrap_replicates"]):
        sample = np.concatenate([indices[index] for index in rng.integers(0, len(indices), len(indices))])
        if set(labels[sample]) == {0, 1}:
            differences.append(float(roc_auc_score(labels[sample], scores[PRIMARY][sample]) - roc_auc_score(labels[sample], ref[sample])))
    if len(differences) < .95 * protocol["bootstrap_replicates"]:
        raise ValueError("Insufficient valid grouped bootstrap replicates")
    report = {"scope": data_protocol["scope"], "coverage": {"drawn": len(manifest["records"]), "scored": len(ids),
              "P_drawn": total_p, "U_drawn": total_u, "P_scored": int(p.sum()), "U_scored": int(u.sum())},
              "metrics": {name: metrics(labels, value, freeze["thresholds"][name], total_p, total_u) for name, value in scores.items()},
              "primary_operation": {"P_domain_coverage_all_drawn": float((eligible & p).sum() / total_p),
                 "U_domain_coverage_all_drawn": float((eligible & u).sum() / total_u),
                 "P_selected_and_eligible_all_drawn": float((eligible & p & selected).sum() / total_p),
                 "U_selected_and_eligible_all_drawn": float((eligible & u & selected).sum() / total_u)},
              "reference_operation": {"P_domain_coverage_all_drawn": float((~ref_ood & p).sum() / total_p),
                                       "U_domain_coverage_all_drawn": float((~ref_ood & u).sum() / total_u)},
              "paired_group_AUC_difference": {"groups": len(indices), "valid": len(differences),
                                             "CI95": np.percentile(differences, [2.5, 97.5]).tolist()},
              "scalar_aggregation": diagnostics, "limits": data_protocol["limits"],
              "deployment": "No deployment from statistical evaluation alone; frozen failed gates cannot be retuned",
              "tuning": "None on holdout; primary, parameters, domain and thresholds fixed at development stage"}
    report["statistical_gates"] = gate_results(report, data_protocol["deployment_gates"])
    report["statistical_passed"] = all(report["statistical_gates"].values())
    report["runtime_qualified"] = False
    predictions = [dict(id=name, observed_label=int(labels[index]), group_id=rows[name]["group_id"],
         scores={key: float(value[index]) for key, value in scores.items()},
         domain_distance=float(distances[index]), out_of_domain=bool(not eligible[index]),
         reference_out_of_domain=bool(ref_ood[index])) for index, name in enumerate(ids)]
    dump(args.output / "predictions.json", predictions)
    dump(args.output / "inventory.json", inventory)
    subgroups = {}
    for metal_set in sorted({tuple(rows[name].get("metals", [])) for name in ids}):
        mask = np.array([tuple(rows[name].get("metals", [])) == metal_set for name in ids])
        if set(labels[mask]) == {0, 1}:
            subgroups["/".join(metal_set)] = {name: metrics(labels[mask], value[mask], freeze["thresholds"][name])
                                              for name, value in scores.items()}
    report["same_metal_sets_scored_only"] = subgroups
    report["subgroup_scope"] = "Scored common metal-set subsets only; preparation failures may lack element annotations"
    if (program_sources() != programs or any(sha(args.fit / name) != expected for name, expected in model_hashes.items())):
        raise RuntimeError("Frozen model/program changed during evaluation")
    dump(args.output / "metrics.json", report)
    print("RAW_PU_HOLDOUT:" + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/pu_raw_multisource_fit_v4.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/models/pu_stable_v1")
    for name in ["data", "features", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    args = parser.parse_args()
    if args.stage == "evaluate" and args.fit is None:
        parser.error("evaluate requires --fit")
    if args.output.exists():
        raise FileExistsError(args.output)
    (fit if args.stage == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
