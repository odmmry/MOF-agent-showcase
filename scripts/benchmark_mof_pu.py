"""Validation-selected MOF P/U source benchmark; never treats U as real failure."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_features import feature_schema_hash


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def threshold_for_u_budget(labels, scores, budget):
    values = np.sort(scores[labels == 0])
    if not len(values) or not 0 < budget < 1:
        raise ValueError("Need validation U samples and a valid selection budget")
    # Select strictly above this quantile, so ties do not inflate validation U selection.
    index = min(len(values) - 1, int(np.floor((1 - budget) * len(values))))
    return float(np.nextafter(values[index], np.inf))


def metrics(labels, scores, threshold, total_p=None, total_u=None):
    positive, unlabeled = labels == 1, labels == 0
    if not positive.any() or not unlabeled.any() or not np.isfinite(scores).all():
        raise ValueError("Metrics require both observed label classes and finite scores")
    selected = scores >= threshold
    return {"source_ROC_AUC": float(roc_auc_score(labels, scores)),
            "source_average_precision": float(average_precision_score(labels, scores)),
            "P_recall": float(selected[positive].mean()), "U_selection_rate": float(selected[unlabeled].mean()),
            "P_recall_all_drawn_including_abstentions": float(selected[positive].sum() / (total_p or positive.sum())),
            "U_selection_rate_all_drawn": float(selected[unlabeled].sum() / (total_u or unlabeled.sum())),
            "P_scored": int(positive.sum()), "U_scored": int(unlabeled.sum()), "threshold": threshold,
            "semantics": "U is an observed hypothetical-source label, not an experimentally unsynthesizable class"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/pu_benchmark_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    features_path = args.features / "features.json"
    features = json.loads(features_path.read_text())
    legacy_path = args.features / "legacy_predictions.json"
    legacy = json.loads(legacy_path.read_text())
    if (protocol.get("graph_policy", "legacy") != "legacy" or
            features.get("graph_policy", "legacy") != "legacy" or legacy.get("graph_policy", "legacy") != "legacy"):
        raise ValueError("Frozen V1/V2 search supports legacy graph caches only; stable migration requires a separate fixed protocol")
    if features["manifest_sha256"] != manifest_hash or legacy["manifest_sha256"] != manifest_hash or legacy["status"] != "complete":
        raise ValueError("Frozen manifest mismatch or unfinished legacy baseline")
    if features["feature_schema_sha256"] != feature_schema_hash(features["feature_names"]):
        raise ValueError("Feature schema hash mismatch")
    by_id = {r["id"]: r for r in manifest["records"]}
    feature_map = {r["id"]: r for r in features["records"] if r["status"] == "success"}
    old_map = {r["id"]: r for r in legacy["predictions"]}
    if len(by_id) != len(manifest["records"]) or len(old_map) != len(legacy["predictions"]) or set(old_map) != set(feature_map):
        raise ValueError("Duplicate IDs or mismatched baseline/feature coverage")
    grouped = {split: {r["group_id"] for r in by_id.values() if r["split"] == split} for split in ["train", "validation", "test"]}
    if any(grouped[a] & grouped[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]):
        raise ValueError("Group leakage")
    records = [by_id[name] for name in sorted(feature_map)]
    for r in records:
        if feature_map[r["id"]]["cif_sha256"] != r["cif_sha256"] or old_map[r["id"]]["bag"] != 100:
            raise ValueError("Wrong CIF hash or incomplete legacy ensemble")
    X = np.array([feature_map[r["id"]]["features"] for r in records], dtype=float)
    y = np.array([r["observed_label"] for r in records])
    old = np.array([old_map[r["id"]]["CLscore"] for r in records])
    if X.shape[1] != len(features["feature_names"]) or not np.isfinite(X).all() or not np.isfinite(old).all():
        raise ValueError("Invalid feature or legacy prediction values")
    model_feature_names = list(features["feature_names"])
    if protocol.get("include_legacy_features", False):
        spread = np.array([old_map[r["id"]]["ensemble_std"] for r in records])
        if not np.isfinite(spread).all():
            raise ValueError("Invalid legacy ensemble spread")
        legacy_inputs = np.column_stack([old, spread])
        if protocol.get("legacy_feature_decimal_places") is not None:
            legacy_inputs = np.round(legacy_inputs, protocol["legacy_feature_decimal_places"])
        X = np.column_stack([X, legacy_inputs])
        model_feature_names += ["legacy_CLscore", "legacy_ensemble_std"]
    indices = {split: np.array([i for i, r in enumerate(records) if r["split"] == split]) for split in grouped}
    for split, index in indices.items():
        if len(index) < 2 or len(set(y[index])) != 2:
            raise ValueError("Insufficient observed labels in split: " + split)
    args.output.mkdir(parents=True, exist_ok=False)
    models_dir = args.output / "models"
    models_dir.mkdir()
    dump(args.output / "frozen_protocol.json", dict(protocol, manifest_sha256=manifest_hash,
         protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
         features_sha256=hashlib.sha256(features_path.read_bytes()).hexdigest(),
         baseline_predictions_sha256=hashlib.sha256(legacy_path.read_bytes()).hexdigest(),
         model_feature_names=model_feature_names,
         model_feature_schema_sha256=feature_schema_hash(model_feature_names),
         program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    train, val, test = (indices[k] for k in ["train", "validation", "test"])
    models, validation, predictions = {}, [], {}

    def register(name, model, complexity):
        models[name] = model
        raw = model.predict_proba(X[val])[:, 1] if not isinstance(model, list) else np.mean([m.predict_proba(X[val])[:, 1] for m in model], axis=0)
        predictions[name] = raw
        for weight in protocol["legacy_blend_weights"]:
            scores = (1 - weight) * raw + weight * old[val]
            threshold = threshold_for_u_budget(y[val], scores, protocol["unlabeled_selection_budget"])
            validation.append({"model": name, "complexity": complexity, "legacy_weight": weight,
                               "metrics": metrics(y[val], scores, threshold)})
        print("Validated", name, flush=True)

    for C in protocol["logistic_C"]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=protocol["seed"]))
        model.fit(X[train], y[train])
        register("logistic_C" + str(C), model, 0)
    positive, unlabeled = train[y[train] == 1], train[y[train] == 0]
    for depth in protocol["catboost_depths"]:
        ensemble = []
        for bag in range(protocol["pu_bags"]):
            seed = protocol["seed"] + bag
            rng = np.random.default_rng(seed)
            sampled = np.concatenate([positive, rng.choice(unlabeled, size=len(positive), replace=True)])
            model = CatBoostClassifier(iterations=protocol["catboost_iterations"], depth=depth,
                        learning_rate=protocol["catboost_learning_rate"], l2_leaf_reg=protocol["catboost_l2_leaf_reg"],
                        loss_function="Logloss", random_seed=seed, thread_count=2, allow_writing_files=False, verbose=False)
            model.fit(X[sampled], y[sampled])
            ensemble.append(model)
            model.save_model(str(models_dir / f"cat_d{depth}_bag{bag}.cbm"))
        register("cat_d" + str(depth), ensemble, depth)
    selected = max(validation, key=lambda item: (item["metrics"]["source_ROC_AUC"], -item["complexity"], -item["legacy_weight"]))
    old_threshold = threshold_for_u_budget(y[val], old[val], protocol["unlabeled_selection_budget"])
    # This artifact is saved BEFORE accessing test predictions or computing test metrics.
    dump(args.output / "validation_selection.json", {"selected": selected, "candidates": validation,
         "baseline_validation": metrics(y[val], old[val], old_threshold),
         "test_evaluation_started": False, "test_not_used_for_selection": True})
    chosen = models[selected["model"]]
    if isinstance(chosen, list):
        raw_test = np.mean([m.predict_proba(X[test])[:, 1] for m in chosen], axis=0)
    else:
        raw_test = chosen.predict_proba(X[test])[:, 1]
        import joblib
        joblib.dump(chosen, models_dir / "selected_logistic.joblib")
    weight = selected["legacy_weight"]
    new_test = (1 - weight) * raw_test + weight * old[test]
    counts = {label: sum(r["split"] == "test" and r["observed_label"] == label for r in by_id.values()) for label in [0, 1]}
    report = {"scope": protocol["task"], "baseline": metrics(y[test], old[test], old_threshold, counts[1], counts[0]),
              "selected": metrics(y[test], new_test, selected["metrics"]["threshold"], counts[1], counts[0]),
              "coverage": {"drawn_test": counts[0] + counts[1], "scored_test": len(test),
                           "P": int((y[test] == 1).sum()) / counts[1], "U": int((y[test] == 0).sum()) / counts[0]},
              "selected_configuration": {k: selected[k] for k in ["model", "legacy_weight"]}, "limits": protocol["scope_limits"]}
    # Paired group bootstrap, rather than treating chemical relatives as independent.
    test_groups = np.array([records[i]["group_id"] for i in test])
    unique_groups = sorted(set(test_groups))
    positions = {group: np.flatnonzero(test_groups == group) for group in unique_groups}
    rng = np.random.default_rng(protocol["seed"])
    differences = []
    for _ in range(2000):
        sample = np.concatenate([positions[g] for g in rng.choice(unique_groups, len(unique_groups), replace=True)])
        if len(set(y[test][sample])) == 2:
            differences.append(roc_auc_score(y[test][sample], new_test[sample]) - roc_auc_score(y[test][sample], old[test][sample]))
    report["paired_group_bootstrap_AUC_difference"] = {"mean_test_difference": report["selected"]["source_ROC_AUC"] - report["baseline"]["source_ROC_AUC"],
         "CI95": np.quantile(differences, [.025, .975]).tolist(), "valid_resamples": len(differences), "groups": len(unique_groups)}
    subgroup = {}
    for metals in sorted({tuple(records[i]["metals"]) for i in test}):
        positions_metals = np.array([j for j, i in enumerate(test) if tuple(records[i]["metals"]) == metals])
        labels = y[test][positions_metals]
        if (labels == 0).sum() >= 10 and (labels == 1).sum() >= 10:
            subgroup[",".join(metals)] = {"baseline": metrics(labels, old[test][positions_metals], old_threshold),
                "selected": metrics(labels, new_test[positions_metals], selected["metrics"]["threshold"])}
    report["common_metal_subgroups_min10_each_source"] = subgroup
    dump(args.output / "test_metrics.json", report)
    dump(args.output / "test_predictions.json", [{"id": records[i]["id"], "group_id": records[i]["group_id"],
         "observed_label": int(y[i]), "source": records[i]["source"], "metals": records[i]["metals"],
         "legacy_CLscore": float(old[i]), "new_PU_reference": float(new_test[j])} for j, i in enumerate(test)])
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
