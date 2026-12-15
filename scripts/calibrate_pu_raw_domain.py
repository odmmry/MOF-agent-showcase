"""Calibrate raw geometry support using V2 development only, leaving coefficients locked."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_reference import PuReference
from scripts.benchmark_mof_pu import threshold_for_u_budget, metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def cached(data, features):
    manifest = load(data / "manifest.json")
    f, old = load(features / "features.json"), load(features / "legacy_predictions.json")
    if f["manifest_sha256"] != sha(data / "manifest.json") or old["manifest_sha256"] != f["manifest_sha256"] or old["status"] != "complete":
        raise ValueError("Cache manifest mismatch or incomplete baseline")
    fm = {r["id"]: r for r in f["records"] if r["status"] == "success"}
    om = {r["id"]: r for r in old["predictions"]}
    if len(om) != len(old["predictions"]) or set(om) != set(fm):
        raise ValueError("Cache ID coverage mismatch")
    rows = []
    for r in manifest["records"]:
        if r["id"] not in fm:
            continue
        feat, base = fm[r["id"]], om[r["id"]]
        if feat["cif_sha256"] != r["cif_sha256"] or base["bag"] != 100:
            raise ValueError("Wrong geometry or incomplete predictor")
        rows.append((r, feat["features"], base))
    return manifest, f["feature_names"], rows


def vector(features, base, metadata):
    x = np.asarray(features, dtype=float)
    if metadata["include_legacy_features"]:
        legacy = np.array([base["CLscore"], base["ensemble_std"]])
        if metadata.get("legacy_feature_decimal_places") is not None:
            legacy = np.round(legacy, metadata["legacy_feature_decimal_places"])
        x = np.concatenate([x, legacy])
    if x.shape != (len(metadata["model_feature_names"]),) or not np.isfinite(x).all():
        raise ValueError("Invalid feature vector")
    return x


def leave_identity_out_distances(standardized, identities, k=5):
    identities = np.asarray(identities)
    if len(identities) != len(standardized) or len(set(identities)) < k + 1:
        raise ValueError("Need at least k+1 independent training identities")
    max_views = max(int((identities == cid).sum()) for cid in set(identities))
    count = min(len(identities), k + max_views)
    distances_all, neighbors = NearestNeighbors(n_neighbors=count, n_jobs=1).fit(standardized).kneighbors(standardized)
    distances = np.array([d[identities[n] != identities[i]][:k] for i, (d, n) in enumerate(zip(distances_all, neighbors))])
    if distances.shape != (len(identities), k):
        raise ValueError("Insufficient identity-independent domain neighbors")
    return distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["relaxed-data", "relaxed-features", "raw-data", "raw-features", "reference", "benchmark", "holdout", "protocol", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    protocol = load(args.protocol)
    holdout = load(args.holdout / "manifest.json")
    if holdout["protocol_sha256"] != sha(args.protocol):
        raise ValueError("Holdout protocol changed")
    source = PuReference(args.reference)
    frozen_v2 = load(args.benchmark / "frozen_protocol.json")
    if frozen_v2["features_sha256"] != sha(args.relaxed_features / "features.json") or frozen_v2["baseline_predictions_sha256"] != sha(args.relaxed_features / "legacy_predictions.json"):
        raise ValueError("V2 caches changed from frozen development experiment")
    if source.metadata["model_type"] != "logistic" or source.metadata["legacy_weight"] != 0:
        raise ValueError("This frozen follow-up only supports the fixed V2 logistic")
    relaxed, names, relaxed_rows = cached(args.relaxed_data, args.relaxed_features)
    raw, raw_names, raw_rows = cached(args.raw_data, args.raw_features)
    if sha(args.relaxed_data / "manifest.json") != source.metadata["manifest_sha256"] or raw["parent_manifest_sha256"] != source.metadata["manifest_sha256"]:
        raise ValueError("Not the V2 development population")
    if names != raw_names or names != source.metadata["base_feature_names"]:
        raise ValueError("Feature schemas differ")
    if any(r["split"] == "test" for r, _, _ in raw_rows):
        raise ValueError("Raw test data cannot calibrate domain or thresholds")
    train_rows = [("relaxed", row) for row in relaxed_rows if row[0]["split"] == "train"]
    train_rows += [("raw", row) for row in raw_rows if row[0]["split"] == "train"]
    val_rows = [row for row in raw_rows if row[0]["split"] == "validation"]
    development_ids = {r["id"] for r, _, _ in relaxed_rows}
    if development_ids & {r["id"] for r in holdout["records"]}:
        raise ValueError("Holdout ID overlap")
    X = np.array([vector(feat, base, source.metadata) for _, (_, feat, base) in train_rows])
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-12] = 1.
    standardized = (X - mean) / scale
    identities = np.array([r["id"] for _, (r, _, _) in train_rows])
    distances = leave_identity_out_distances(standardized, identities)
    cutoff = float(np.quantile(distances.mean(axis=1) / np.sqrt(X.shape[1]), .95))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "domain.npz", mean=mean, scale=scale, train_scaled=standardized)
    metadata = copy.deepcopy(source.metadata)
    metadata.update(diagnostic_only=True, domain_threshold=cutoff, resources_sha256={"domain.npz": sha(args.output / "domain.npz")},
                    validation_scope="QMOF public raw + DFT P/U source follow-up, holdout pending; diagnostic only",
                    limitations=protocol["limits"], domain_method=protocol["domain_method"],
                    original_predictive_metadata_sha256=source.metadata_sha256,
                    raw_domain_protocol_sha256=sha(args.protocol), domain_training_vectors=len(train_rows),
                    domain_training_unique_IDs=len({r["id"] for _, (r, _, _) in train_rows}))
    # Write only a diagnostic artifact. A heldout result cannot overwrite it.
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    updated = PuReference(args.output, allow_diagnostic=True)
    y = np.array([r["observed_label"] for r, _, _ in val_rows])
    if min(int((y == 1).sum()), int((y == 0).sum())) < 10:
        raise ValueError("Insufficient raw validation labels")
    records, old_scores, new_scores = [], [], []
    for row, feat, base in val_rows:
        prediction = updated.predict(feat, names, base["CLscore"], base["ensemble_std"])
        old_scores.append(base["CLscore"]); new_scores.append(prediction["score"])
        records.append({"id": row["id"], "observed_label": row["observed_label"], "legacy": base["CLscore"],
                        "new": prediction["score"], "out_of_domain": prediction["applicability_domain"]["out_of_domain"]})
    old_scores, new_scores = np.array(old_scores), np.array(new_scores)
    thresholds = {"legacy": threshold_for_u_budget(y, old_scores, protocol["validation_U_budget"]),
                  "new": threshold_for_u_budget(y, new_scores, protocol["validation_U_budget"])}
    freeze = {"protocol": protocol, "protocol_sha256": sha(args.protocol), "holdout_manifest_sha256": sha(args.holdout / "manifest.json"),
              "source_metadata_sha256": source.metadata_sha256, "diagnostic_metadata_sha256": updated.metadata_sha256,
              "domain_resource_sha256": sha(args.output / "domain.npz"), "program_sha256": sha(Path(__file__)),
              "inputs_sha256": {str(p): sha(p) for p in [args.relaxed_data / "manifest.json", args.relaxed_features / "features.json",
                                     args.relaxed_features / "legacy_predictions.json", args.raw_data / "manifest.json",
                                     args.raw_features / "features.json", args.raw_features / "legacy_predictions.json"]},
              "thresholds": thresholds, "train_vectors": len(train_rows), "train_unique_IDs": metadata["domain_training_unique_IDs"],
              "validation": {"P": int((y == 1).sum()), "U": int((y == 0).sum()),
                             "legacy": metrics(y, old_scores, thresholds["legacy"]), "new": metrics(y, new_scores, thresholds["new"])},
              "coefficient_fingerprint_sha256": hashlib.sha256(json.dumps(metadata["logistic"], sort_keys=True).encode()).hexdigest(),
              "fitting_scope": "No predictive model fit; train-only domain augmentation and raw-validation operating thresholds"}
    (args.output / "calibration_freeze.json").write_text(json.dumps(freeze, indent=2, allow_nan=False) + "\n")
    (args.output / "validation_predictions.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"domain_cutoff": cutoff, "train_vectors": len(train_rows), "validation_P": int((y == 1).sum()),
                      "validation_U": int((y == 0).sum()), "thresholds": thresholds, "diagnostic_only": True}), flush=True)


if __name__ == "__main__":
    main()
