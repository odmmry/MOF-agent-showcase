"""Export a selected P/U model with numeric metadata, hashes and scope gates."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_features import feature_schema_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((args.benchmark / "frozen_protocol.json").read_text())
    if protocol.get("graph_policy", "legacy") != "legacy":
        raise ValueError("Frozen V1/V2 export supports legacy graph caches only; a new graph policy requires its own verified benchmark")
    selection = json.loads((args.benchmark / "validation_selection.json").read_text())["selected"]
    metrics = json.loads((args.benchmark / "test_metrics.json").read_text())
    manifest_path, feature_path = args.data / "manifest.json", args.features / "features.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != protocol["manifest_sha256"] or hashlib.sha256(feature_path.read_bytes()).hexdigest() != protocol["features_sha256"]:
        raise ValueError("Export sources differ from frozen benchmark")
    improves = metrics["selected"]["source_ROC_AUC"] > metrics["baseline"]["source_ROC_AUC"] and metrics["paired_group_bootstrap_AUC_difference"]["CI95"][0] > 0
    matched_scope = protocol["protocol_version"] == "qmof-matched-pu-v2"
    if not args.diagnostic_only and (not improves or not matched_scope):
        raise ValueError("Deployment gate failed: require matched-domain protocol and positive paired-group AUC interval; diagnostic export remains possible")
    manifest = json.loads(manifest_path.read_text())
    feature_data = json.loads(feature_path.read_text())
    features = {r["id"]: r["features"] for r in feature_data["records"] if r["status"] == "success"}
    old = {r["id"]: r for r in json.loads((args.features / "legacy_predictions.json").read_text())["predictions"]}
    if hashlib.sha256((args.features / "legacy_predictions.json").read_bytes()).hexdigest() != protocol["baseline_predictions_sha256"]:
        raise ValueError("Legacy predictions differ from benchmark")
    train_ids = [r["id"] for r in manifest["records"] if r["split"] == "train" and r["id"] in features and r["id"] in old]
    X = np.array([features[name] for name in train_ids], dtype=float)
    base_names = feature_data["feature_names"]
    names = list(base_names)
    include_legacy = protocol.get("include_legacy_features", False)
    if include_legacy:
        legacy_inputs = np.column_stack([[old[name]["CLscore"] for name in train_ids], [old[name]["ensemble_std"] for name in train_ids]])
        if protocol.get("legacy_feature_decimal_places") is not None:
            legacy_inputs = np.round(legacy_inputs, protocol["legacy_feature_decimal_places"])
        X = np.column_stack([X, legacy_inputs])
        names += ["legacy_CLscore", "legacy_ensemble_std"]
    if len(X) < 6 or not np.isfinite(X).all():
        raise ValueError("Insufficient finite training vectors for applicability heuristic")
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (X - mean) / scale
    distances = NearestNeighbors(n_neighbors=6).fit(standardized).kneighbors(standardized)[0][:, 1:6]
    threshold = float(np.quantile(distances.mean(axis=1) / np.sqrt(X.shape[1]), .95))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "domain.npz", mean=mean, scale=scale, train_scaled=standardized)
    meta = {"schema_version": 1, "diagnostic_only": args.diagnostic_only, "experimental_probability": False,
            "graph_policy": "legacy",
            "base_feature_names": base_names, "base_feature_schema_sha256": feature_schema_hash(base_names),
            "model_feature_names": names, "include_legacy_features": include_legacy,
            "legacy_feature_decimal_places": protocol.get("legacy_feature_decimal_places"),
            "manifest_sha256": protocol["manifest_sha256"], "legacy_weight": selection["legacy_weight"],
            "validation_threshold": selection["metrics"]["threshold"], "domain_threshold": threshold,
            "domain_method": "train-only standardized 5NN RMS, scale floor 1e-12, leave-one-out 95th percentile",
            "validation_scope": "QMOF DFT-relaxed P/U source discrimination" if matched_scope else "mixed-source V1 diagnostic; external validation failed",
            "test_metrics": metrics, "limitations": protocol["scope_limits"],
            "model_files": [], "resources_sha256": {},
            "export_program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    name = selection["model"]
    if name.startswith("cat_d"):
        meta["model_type"] = "catboost"
        depth = int(name[len("cat_d"):])
        for bag in range(protocol["pu_bags"]):
            filename = f"cat_d{depth}_bag{bag}.cbm"
            shutil.copyfile(args.benchmark / "models" / filename, args.output / filename)
            meta["model_files"].append(filename)
    else:
        meta["model_type"] = "logistic"
        pipeline = joblib.load(args.benchmark / "models" / "selected_logistic.joblib")
        scaler, logistic = pipeline.steps[0][1], pipeline.steps[1][1]
        if logistic.classes_.tolist() != [0, 1]:
            raise ValueError("Unexpected logistic label orientation")
        meta["logistic"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                            "coef": logistic.coef_[0].tolist(), "intercept": float(logistic.intercept_[0])}
    meta["resources_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.iterdir() if p.is_file()}
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "diagnostic_only": args.diagnostic_only, "model": name}), flush=True)


if __name__ == "__main__":
    main()
