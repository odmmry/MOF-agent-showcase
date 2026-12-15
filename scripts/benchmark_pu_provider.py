"""Fixed V5 development fit and provider-held-out evaluation; no test-driven tuning."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_reference import PuReference
from mof_agent.structure import inspect_cif
from scripts.benchmark_mof_pu import metrics
from scripts.benchmark_pu_raw_multisource import scalar_ensemble, reference_ensemble, numeric_predict, domain_distances, source_predictions
from scripts.calibrate_pu_raw_domain import leave_identity_out_distances
from scripts.provider_pu_methods import PROVIDER_ALIASES, balanced_provider_group_weights, provider_budget_threshold

FROZEN = ROOT / "reports/2026-11-16/provider-v5-data"
PRIMARY = "catboost_graph_plus_legacy"
HEADS = [PRIMARY, "catboost_graph_only", "catboost_composition_density", "logistic_full"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def program_sources():
    names = ["scripts/benchmark_pu_provider.py", "scripts/cache_pu_provider.py", "scripts/provider_pu_methods.py", "scripts/benchmark_pu_raw_multisource.py",
             "scripts/benchmark_mof_pu.py", "scripts/calibrate_pu_raw_domain.py", "mof_agent/pu_features.py",
             "mof_agent/pu_reference.py", "mof_agent/pu_migration.py", "mof_agent/structure.py", "mof_agent/neighbors.py", "mof_agent/synth.py", "scripts/cache_pu_features.py"]
    return {name: sha(ROOT / name) for name in names}


def checked_manifest(path, configuration, role):
    if sha(path) != configuration[role + "_manifest_sha256"]:
        raise ValueError("Frozen V5 " + role + " manifest changed")
    value = load(path)
    rows = value["records"]
    if (value.get("partition_role") != role or value.get("protocol_sha256") != configuration["data_protocol_sha256"]
            or not value.get("preparation_sufficient") or len({r["id"] for r in rows}) != len(rows)
            or any(r.get("partition_role") != role for r in rows)
            or {r["split"] for r in rows} != ({"train", "validation"} if role == "development" else {"test"})):
        raise ValueError("Wrong V5 role/partition; holdout must not enter development")
    return value


def inputs(args, role):
    if args.protocol.read_bytes() != (FROZEN / "fit_protocol_before_cache.json").read_bytes():
        raise ValueError("Fit protocol differs from pre-cache archive")
    config = load(args.protocol)
    data_protocol_path = ROOT / "configs/pu_raw_provider_v5.json"
    if sha(data_protocol_path) != config["data_protocol_sha256"] or config["primary"] != PRIMARY or config["provider_aliases"] != PROVIDER_ALIASES:
        raise ValueError("Data protocol, primary or provider interpretation changed")
    if importlib.metadata.version("catboost") != config["catboost_version"]:
        raise ValueError("Wrong fixed CatBoost version")
    protocol = load(data_protocol_path)
    manifest = checked_manifest(args.data / "manifest.json", config, role)
    features, baseline = (load(args.features / name) for name in ["features.json", "legacy_predictions.json"])
    completion = load(args.features / "completed.json")
    if completion.get("role") != role or completion.get("all_rows") != len(manifest["records"]) or completion.get("no_source_input_changes") is not True:
        raise ValueError("Cache has not passed its final completion guards")
    reference = PuReference(args.reference)
    if reference.metadata_sha256 != protocol["model_plan"]["comparators"]["fixed_DFT_reference_metadata_sha256"]:
        raise ValueError("Frozen DFT comparator changed")
    if sha(args.v4_fit / "models.json") != protocol["model_plan"]["comparators"]["fixed_V4_models_sha256"]:
        raise ValueError("Frozen V4 comparator changed")
    for value in [features, baseline]:
        if (value["manifest_sha256"] != sha(args.data / "manifest.json") or value["graph_policy"] != config["graph_policy"]
                or value["reference_normalization"] != config["reference_normalization"]):
            raise ValueError("Wrong cache role, graph or normalization")
    if (baseline["status"] != "complete" or baseline["model_assets_sha256"] != reference.metadata["backbone_assets_sha256"]
            or features["feature_program_sha256"] != sha(ROOT / "mof_agent/pu_features.py")
            or features["program_sha256"] != sha(ROOT / "scripts/cache_pu_provider.py")):
        raise ValueError("Incomplete cache or changed backbone/feature code")
    names = features["feature_names"]
    if names != reference.metadata["base_feature_names"] or len(names) != 268 or features["feature_schema_sha256"] != feature_schema_hash(names):
        raise ValueError("Pooled feature layout changed")
    rows = {r["id"]: r for r in manifest["records"]}
    fm, sm = ({r["id"]: r for r in values} for values in [features["records"], baseline["predictions"]])
    success = {cid for cid, row in fm.items() if row["status"] == "success"}
    if len(fm) != len(features["records"]) or len(sm) != len(baseline["predictions"]) or set(fm) != set(rows) or set(sm) != success:
        raise ValueError("Duplicate/missing feature or score identities")
    ids = sorted(success)
    scalars, old_scalars = [], []
    for cid in ids:
        row, feat = rows[cid], fm[cid]
        if (row["status"] != "success" or feat["cif_sha256"] != row["cif_sha256"]
                or sha(args.data / "cifs" / (cid + ".cif")) != row["cif_sha256"]
                or sha(args.features / "normalized-cifs" / (cid + ".cif")) != feat["tool_cif_sha256"]
                or sha(args.features / "graphs" / (cid + ".pickle")) != feat["graph_sha256"]):
            raise ValueError("Source/normalized CIF or graph changed")
        scalars.append(scalar_ensemble(sm[cid]))
        old_scalars.append(reference_ensemble(sm[cid]))
    pooled = np.asarray([fm[cid]["features"] for cid in ids], dtype=float)
    scalar = np.asarray(scalars, dtype=float)
    if pooled.shape != (len(ids), 268) or not np.isfinite(pooled).all():
        raise ValueError("Malformed/nonfinite pooled matrix")
    matrix = np.column_stack([pooled, np.round(scalar, config["legacy_decimal_places"])])
    return config, protocol, manifest, rows, ids, matrix, pooled, scalar, np.asarray(old_scalars), names, reference


def basic_inventory(data, manifest):
    results = {}
    for index, row in enumerate(manifest["records"]):
        result = dict(id=row["id"], basic_eligible=False)
        if row["status"] == "success":
            path = data / "cifs" / (row["id"] + ".cif")
            if sha(path) != row["cif_sha256"]:
                raise ValueError("Basic-check source CIF changed")
            structure = inspect_cif(path)
            result.update(structure=structure, basic_eligible=bool(structure.get("status") == "success" and structure.get("ordered")
                and structure.get("has_carbon") and structure.get("metals") and structure.get("has_atomic_overlap") is False))
        else:
            result["error"] = row.get("error", "Preparation failed, retained")
        results[row["id"]] = result
        if (index + 1) % 250 == 0:
            print("Basic input checks", index + 1, flush=True)
    return results


def predict_head(root, model, matrix):
    indices = model["feature_indices"]
    if not indices or any(type(i) is not int or i < 0 or i >= matrix.shape[1] for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("Invalid frozen head layout")
    value = matrix[:, indices]
    if model["kind"] == "logistic":
        return numeric_predict(model, value)
    if model["kind"] != "catboost" or Path(model["file"]).name != model["file"] or sha(root / model["file"]) != model["file_sha256"]:
        raise ValueError("Invalid or changed native model")
    mean, scale = np.asarray(model["mean"]), np.asarray(model["scale"])
    if mean.shape != (len(indices),) or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid input transform")
    transformed = (value - mean) / scale
    if not np.isfinite(transformed).all():
        raise ValueError("Nonfinite transformed input")
    from catboost import CatBoostClassifier
    classifier = CatBoostClassifier().load_model(str(root / model["file"]))
    if list(classifier.classes_) != [0, 1] or len(classifier.feature_names_) != len(indices):
        raise ValueError("Native classifier source class/layout mismatch")
    scores = np.asarray(classifier.predict_proba(transformed)[:, 1], dtype=float)
    if scores.shape != (len(matrix),) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid native source scores")
    return scores


def comparator_scores(args, reference, names, pooled, old_scalar, matrix, scalar):
    ref, ood = source_predictions(reference, pooled, names, old_scalar)
    v4 = numeric_predict(load(args.v4_fit / "models.json")["pooled_graph_plus_legacy"], matrix)
    return dict(fixed_DFT_reference=ref, fixed_V4_reference=v4, original_CLscore=scalar[:, 0]), ood


def fit(args):
    config, protocol, manifest, rows, ids, matrix, pooled, scalar, old_scalar, names, reference = inputs(args, "development")
    sources = program_sources()
    train = np.array([rows[cid]["split"] == "train" for cid in ids])
    val = ~train
    labels = np.array([rows[cid]["observed_label"] for cid in ids])
    if set(labels[train]) != {0, 1} or set(labels[val]) != {0, 1}:
        raise ValueError("Both source classes required in train/validation")
    train_rows = [rows[cid] for cid, yes in zip(ids, train) if yes]
    val_rows = [rows[cid] for cid, yes in zip(ids, val) if yes]
    weights = balanced_provider_group_weights(train_rows)
    args.output.mkdir(parents=True)
    request = dict(fit_configuration=config, data_protocol=protocol, feature_names=names, program_sha256=sources,
        inputs_sha256={str(path): sha(path) for path in [args.protocol, args.data / "manifest.json", args.features / "features.json",
                args.features / "legacy_predictions.json", args.features / "completed.json", args.v4_fit / "models.json", args.reference / "metadata.json"]},
        versions={name: importlib.metadata.version(name) for name in ["numpy", "scikit-learn", "catboost", "pymatgen"]},
        scope="Development only; no ARC data or holdout model inference")
    dump(args.output / "request.json", request)
    for name in sources:
        path = args.output / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    mean, scale = matrix[train].mean(axis=0), matrix[train].std(axis=0)
    scale[scale < 1e-12] = 1.
    normalized = (matrix - mean) / scale
    composition = [i for i, name in enumerate(names) if name.startswith("atom_mean_") or name in {"atom_density", "mass_density"}]
    if len(composition) != 94:
        raise ValueError("Composition control layout changed")
    layouts = {PRIMARY: list(range(270)), "catboost_graph_only": list(range(268)), "catboost_composition_density": composition, "logistic_full": list(range(270))}
    models, checks, scores = {}, {}, {}
    from catboost import CatBoostClassifier
    for name, indices in layouts.items():
        meta = dict(mean=mean[indices].tolist(), scale=scale[indices].tolist(), feature_indices=indices)
        if name == "logistic_full":
            classifier = LogisticRegression(C=1., class_weight=None, max_iter=2000, solver="lbfgs", random_state=20261116)
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                classifier.fit(normalized[train][:, indices], labels[train], sample_weight=weights)
            if classifier.n_iter_.max() >= 2000:
                raise ValueError("Fixed logistic control did not converge; no parameter retry")
            meta.update(kind="logistic", coef=classifier.coef_[0].tolist(), intercept=float(classifier.intercept_[0]))
            notes = [str(item.message) for item in observed]
        else:
            classifier = CatBoostClassifier(**protocol["model_plan"]["primary_parameters"])
            classifier.fit(normalized[train][:, indices], labels[train], sample_weight=weights)
            filename = name + ".cbm"
            classifier.save_model(str(args.output / filename))
            meta.update(kind="catboost", file=filename, file_sha256=sha(args.output / filename))
            notes = []
        expected = classifier.predict_proba(normalized[train][:, indices])[:, 1]
        actual = predict_head(args.output, meta, matrix[train])
        delta = float(np.max(np.abs(expected - actual)))
        if delta > 1e-12:
            raise ValueError("Export/load numeric parity failed")
        models[name] = meta
        checks[name] = dict(training_export_max_difference=delta, warnings=notes)
        scores[name] = predict_head(args.output, meta, matrix[val])
        print("Fixed head fitted", name, flush=True)
    baseline, ref_ood = comparator_scores(args, reference, names, pooled[val], old_scalar[val], matrix[val], scalar[val])
    scores.update(baseline)
    thresholds, calibration = {}, {}
    for name, values in scores.items():
        thresholds[name], calibration[name] = provider_budget_threshold(val_rows, values, config["validation_U_budget"])
    groups = np.array([r["group_id"] for r in train_rows])
    distances = leave_identity_out_distances(normalized[train], groups, k=5)
    cutoff = float(np.quantile(distances.mean(axis=1) / np.sqrt(matrix.shape[1]), .95))
    np.savez_compressed(args.output / "domain.npz", mean=mean, scale=scale, train_scaled=normalized[train])
    dump(args.output / "models.json", models)
    domain = dict(mean=mean, scale=scale, train_scaled=normalized[train])
    val_distance = domain_distances(matrix[val], domain)
    val_manifest = dict(records=[r for r in manifest["records"] if r["split"] == "validation"])
    basic = basic_inventory(args.data, val_manifest)
    totals = {label: sum(r["observed_label"] == label for r in val_manifest["records"]) for label in [0, 1]}
    eligible = np.array([basic[r["id"]]["basic_eligible"] for r in val_rows]) & (val_distance <= cutoff)
    metrics_out = {name: metrics(labels[val], values, thresholds[name], totals[1], totals[0]) for name, values in scores.items()}
    dump(args.output / "validation_basic_inputs.json", list(basic.values()))
    dump(args.output / "validation_predictions.json", [dict(id=row["id"], observed_label=row["observed_label"],
        source_provider=row["source_provider"], group_id=row["group_id"], scores={key: float(value[i]) for key, value in scores.items()},
        domain_distance=float(val_distance[i]), basic_eligible=basic[row["id"]]["basic_eligible"], eligible=bool(eligible[i]),
        reference_out_of_domain=bool(ref_ood[i])) for i, row in enumerate(val_rows)])
    dump(args.output / "sample_weights.json", [dict(id=row["id"], weight=float(weight)) for row, weight in zip(train_rows, weights)])
    if sources != program_sources() or any(sha(path) != value for path, value in request["inputs_sha256"].items()):
        raise RuntimeError("Executable or development input changed during fixed fit")
    resources = {name: sha(args.output / name) for name in ["request.json", "models.json", "domain.npz"] + [models[name]["file"] for name in HEADS if models[name]["kind"] == "catboost"]}
    freeze = dict(primary=PRIMARY, resources_sha256=resources, thresholds=thresholds, calibration=calibration,
        domain_threshold=cutoff, training_scored=int(train.sum()), validation_scored=int(val.sum()), training_groups=len(set(groups)),
        validation_metrics=metrics_out, fit_checks=checks, validation_eligible_coverage={str(label): float((eligible & (labels[val] == label)).sum() / totals[label]) for label in [0, 1]},
        test_predictions_computed=False, diagnostic_only=True, runtime_qualified=False)
    dump(args.output / "frozen_fit.json", freeze)
    print("V5_FIXED_FIT:" + json.dumps(freeze), flush=True)


def checked_fit(root):
    registry = load(FROZEN / "fit_freeze_record_before_holdout.json")
    required = {"request.json", "models.json", "domain.npz", "frozen_fit.json"} | {name + ".cbm" for name in HEADS if name != "logistic_full"}
    if set(registry.get("resources_sha256", {})) != required or any(sha(root / name) != expected for name, expected in registry["resources_sha256"].items()):
        raise ValueError("Pre-holdout frozen model/domain/cutoff resource changed")
    freeze, request = load(root / "frozen_fit.json"), load(root / "request.json")
    if freeze["primary"] != PRIMARY or freeze.get("test_predictions_computed") is not False or not freeze["diagnostic_only"]:
        raise ValueError("Not a frozen diagnostic V5 development fit")
    if any(sha(root / name) != value for name, value in freeze["resources_sha256"].items()) or request["program_sha256"] != program_sources():
        raise ValueError("Frozen fitted model or executable changed")
    if any(sha(path) != value for path, value in request["inputs_sha256"].items()):
        raise ValueError("Frozen development inputs changed")
    return freeze, request


def paired_bootstrap(labels, primary, comparators, groups, seed, count):
    indices = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
    rng = np.random.default_rng(seed)
    values = {key: [] for key in comparators}
    for _ in range(count):
        selected = np.concatenate([indices[i] for i in rng.integers(0, len(indices), len(indices))])
        if set(labels[selected]) == {0, 1}:
            score = roc_auc_score(labels[selected], primary[selected])
            for key, compare in comparators.items():
                values[key].append(float(score - roc_auc_score(labels[selected], compare[selected])))
    if any(len(value) < .95 * count for value in values.values()):
        raise ValueError("Insufficient grouped bootstrap source classes")
    return {key: dict(groups=len(indices), valid=len(value), CI95=np.percentile(value, [2.5, 97.5]).tolist()) for key, value in values.items()}


def gate_results(report, gates):
    coverage, operation = report["coverage"], report["primary_operation"]
    results = dict(enough_P=coverage["P_scored"] >= gates["minimum_P_scored"], enough_U=coverage["U_scored"] >= gates["minimum_U_scored"],
        enough_groups=report["paired_group_AUC_difference"]["fixed_DFT_reference"]["groups"] >= gates["minimum_test_groups"],
        P_eligible_coverage=operation["P_eligible_all_drawn"] >= gates["minimum_P_domain_coverage"], U_eligible_coverage=operation["U_eligible_all_drawn"] >= gates["minimum_U_domain_coverage"],
        P_selected_eligible=operation["P_selected_and_eligible_all_drawn"] >= gates["minimum_P_selected_and_eligible_fraction"],
        U_selected_eligible=operation["U_selected_and_eligible_all_drawn"] <= gates["maximum_U_selected_and_eligible_fraction"],
        AUC_gain_DFT=report["paired_group_AUC_difference"]["fixed_DFT_reference"]["CI95"][0] > gates["new_minus_fixed_reference_source_AUC_group_bootstrap_CI95_lower"],
        AUC_gain_V4=report["paired_group_AUC_difference"]["fixed_V4_reference"]["CI95"][0] > gates["new_minus_fixed_V4_source_AUC_group_bootstrap_CI95_lower"])
    for name in ["ARC-DB7", "ARC-DB15"]:
        provider = report["heldout_U_providers"][name]
        results[name + "_enough_scored"] = provider["scored"] >= gates["each_heldout_U_provider_minimum_scored"]
        results[name + "_U_budget"] = provider["selected_and_eligible_all_drawn"] <= gates["each_heldout_U_provider_maximum_selected_and_eligible_fraction"]
    return results


def evaluate(args):
    frozen, request = checked_fit(args.fit)
    config, protocol, manifest, rows, ids, matrix, pooled, scalar, old_scalar, names, reference = inputs(args, "holdout")
    if config != request["fit_configuration"] or protocol != request["data_protocol"]:
        raise ValueError("Evaluation protocol differs from frozen fit")
    args.output.mkdir(parents=True)
    guards = {str(path): sha(path) for path in [args.data / "manifest.json", args.features / "features.json", args.features / "legacy_predictions.json"]}
    dump(args.output / "before_predictions.json", dict(inputs_sha256=guards, fit_freeze_sha256=sha(args.fit / "frozen_fit.json"), program_sha256=program_sources()))
    models = load(args.fit / "models.json")
    scores = {name: predict_head(args.fit, models[name], matrix) for name in HEADS}
    baseline, ref_ood = comparator_scores(args, reference, names, pooled, old_scalar, matrix, scalar)
    scores.update(baseline)
    with np.load(args.fit / "domain.npz", allow_pickle=False) as data:
        domain = {key: data[key] for key in data.files}
    distance = domain_distances(matrix, domain)
    basic = basic_inventory(args.data, manifest)
    basic_ok = np.array([basic[cid]["basic_eligible"] for cid in ids])
    eligible = basic_ok & (distance <= frozen["domain_threshold"])
    labels = np.array([rows[cid]["observed_label"] for cid in ids])
    groups = np.array([rows[cid]["group_id"] for cid in ids])
    selected = scores[PRIMARY] >= frozen["thresholds"][PRIMARY]
    totals = {label: sum(r["observed_label"] == label for r in manifest["records"]) for label in [0, 1]}
    paired = paired_bootstrap(labels, scores[PRIMARY], {name: scores[name] for name in ["fixed_DFT_reference", "fixed_V4_reference"]}, groups, protocol["bootstrap_seed"], protocol["bootstrap_replicates"])
    report = dict(scope=protocol["scope"], coverage=dict(drawn=len(rows), scored=len(ids), P_drawn=totals[1], U_drawn=totals[0], P_scored=int((labels == 1).sum()), U_scored=int((labels == 0).sum())),
        metrics={name: metrics(labels, value, frozen["thresholds"][name], totals[1], totals[0]) for name, value in scores.items()},
        primary_operation={}, heldout_U_providers={}, paired_group_AUC_difference=paired,
        runtime_qualified=False, tuning="None: fixed primary, weights, validation cutoffs, input policy and domain", limits=protocol["limits"])
    for label, name in [(1, "P"), (0, "U")]:
        mask = labels == label
        report["primary_operation"].update({name + "_domain_only_all_drawn": float(((distance <= frozen["domain_threshold"]) & mask).sum() / totals[label]),
            name + "_eligible_all_drawn": float((eligible & mask).sum() / totals[label]),
            name + "_selected_and_eligible_all_drawn": float((selected & eligible & mask).sum() / totals[label])})
    for provider in ["ARC-DB7", "ARC-DB15"]:
        drawn = sum(r["source_provider"] == provider and r["observed_label"] == 0 for r in manifest["records"])
        mask = np.array([rows[cid]["source_provider"] == provider and rows[cid]["observed_label"] == 0 for cid in ids])
        report["heldout_U_providers"][provider] = dict(drawn=drawn, scored=int(mask.sum()), selected_and_eligible_all_drawn=float((mask & selected & eligible).sum() / drawn), eligible_all_drawn=float((mask & eligible).sum() / drawn))
    report["statistical_gates"] = gate_results(report, protocol["deployment_gates"])
    report["statistical_passed"] = all(report["statistical_gates"].values())
    dump(args.output / "predictions.json", [dict(id=cid, observed_label=int(labels[i]), group_id=rows[cid]["group_id"], source_provider=rows[cid]["source_provider"],
        scores={key: float(value[i]) for key, value in scores.items()}, domain_distance=float(distance[i]), basic_eligible=bool(basic_ok[i]), eligible=bool(eligible[i]), reference_out_of_domain=bool(ref_ood[i])) for i, cid in enumerate(ids)])
    dump(args.output / "basic_inputs.json", list(basic.values()))
    dump(args.output / "inventory.json", [dict(id=r["id"], observed_label=r["observed_label"], preparation_status=r["status"], scored=r["id"] in set(ids), error=r.get("error")) for r in manifest["records"]])
    if any(sha(path) != value for path, value in guards.items()):
        raise RuntimeError("Evaluation inputs changed")
    checked_fit(args.fit)
    dump(args.output / "metrics.json", report)
    print("V5_PROVIDER_HOLDOUT:" + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/pu_raw_provider_fit_v5.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/models/pu_stable_v1")
    parser.add_argument("--v4-fit", type=Path, default=ROOT / "outputs/pu-raw-v4-fit-reference-corrected/fit")
    for name in ["data", "features", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stage == "evaluate" and args.fit is None:
        parser.error("evaluate requires --fit")
    (fit if args.stage == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
