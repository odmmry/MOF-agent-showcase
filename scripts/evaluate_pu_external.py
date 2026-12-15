"""Evaluate the frozen v1 model on an external source; no fitting or threshold changes."""
import argparse
import hashlib
import json
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark_mof_pu import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--reference-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads((args.benchmark / "validation_selection.json").read_text())
    name = selection["selected"]["model"]
    if not name.startswith("cat_d"):
        raise ValueError("This external evaluator requires the selected CatBoost ensemble")
    depth = int(name[len("cat_d"):])
    protocol = json.loads((args.benchmark / "frozen_protocol.json").read_text())
    reference_file = args.reference_features / "features.json"
    if hashlib.sha256(reference_file.read_bytes()).hexdigest() != protocol["features_sha256"]:
        raise ValueError("Development feature cache differs from frozen protocol")
    reference = json.loads(reference_file.read_text())
    models, hashes = [], {}
    for i in range(protocol["pu_bags"]):
        path = args.benchmark / "models" / f"cat_d{depth}_bag{i}.cbm"
        model = CatBoostClassifier()
        model.load_model(str(path))
        models.append(model)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    feature_data = json.loads((args.features / "features.json").read_text())
    if feature_data["feature_schema_sha256"] != reference["feature_schema_sha256"] or feature_data["feature_names"] != reference["feature_names"]:
        raise ValueError("External feature schema does not match the fitted model")
    old_data = json.loads((args.features / "legacy_predictions.json").read_text())
    expected = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if feature_data["manifest_sha256"] != expected or old_data["manifest_sha256"] != expected or old_data["status"] != "complete":
        raise ValueError("External results are incomplete or refer to a different manifest")
    features = {r["id"]: r for r in feature_data["records"] if r["status"] == "success"}
    old = {r["id"]: r for r in old_data["predictions"]}
    records = [r for r in manifest["records"] if r["id"] in features and r["id"] in old]
    X = np.array([features[r["id"]]["features"] for r in records])
    y = np.array([r["observed_label"] for r in records])
    old_scores = np.array([old[r["id"]]["CLscore"] for r in records])
    weight = selection["selected"]["legacy_weight"]
    new_scores = (1 - weight) * np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0) + weight * old_scores
    p = sum(r["observed_label"] == 1 for r in manifest["records"])
    u = len(manifest["records"]) - p
    old_threshold = selection["baseline_validation"]["threshold"]
    new_threshold = selection["selected"]["metrics"]["threshold"]
    report = {"population": manifest["task"], "tuning": "none; original model and validation thresholds fixed",
              "manifest_sha256": expected, "model_sha256": hashes,
              "selection_sha256": hashlib.sha256((args.benchmark / "validation_selection.json").read_bytes()).hexdigest(),
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "baseline": metrics(y, old_scores, old_threshold, p, u),
              "v1_selected": metrics(y, new_scores, new_threshold, p, u),
              "coverage": {"drawn": p + u, "scored": len(records), "P_drawn": p, "U_drawn": u},
              "source": manifest["source"], "preprocessing": manifest["preprocessing"],
              "limitations": ["External P/U source labels do not establish experimental failure",
                              "Shared coarse chemistry/linker/topology between development and external data is possible",
                              "Dataset chosen as a post-result diagnostic, not an untouched prespecified primary holdout"]}
    subgroup = {}
    for metals in sorted({tuple(r["metals"]) for r in records}):
        idx = np.array([i for i, r in enumerate(records) if tuple(r["metals"]) == metals])
        if (y[idx] == 0).sum() >= 10 and (y[idx] == 1).sum() >= 10:
            subgroup[",".join(metals)] = {"baseline": metrics(y[idx], old_scores[idx], old_threshold),
                                       "v1_selected": metrics(y[idx], new_scores[idx], new_threshold)}
    report["common_metal_subgroups_min10_each_source"] = subgroup
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "predictions.json").write_text(json.dumps([{**{k: r[k] for k in ["id", "observed_label", "source", "source_subtype", "group_id"]},
         "legacy_CLscore": float(old_scores[i]), "v1_PU_reference": float(new_scores[i])} for i, r in enumerate(records)], indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
