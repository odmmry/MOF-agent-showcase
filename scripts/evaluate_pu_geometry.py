"""Compare locked P/U predictors on paired public raw/DFT CIFs; never fit or tune."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_reference import PuReference
from benchmark_mof_pu import metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "features", "benchmark", "relaxed-features", "reference", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    manifest = load(args.data / "manifest.json")
    features = load(args.features / "features.json")
    old = load(args.features / "legacy_predictions.json")
    frozen = load(args.benchmark / "frozen_protocol.json")
    selection = load(args.benchmark / "validation_selection.json")
    if features["manifest_sha256"] != sha(args.data / "manifest.json") or old["manifest_sha256"] != features["manifest_sha256"] or old["status"] != "complete":
        raise ValueError("Mismatched or unfinished raw feature inference")
    if manifest["parent_selection_sha256"] != sha(args.benchmark / "validation_selection.json") or manifest["parent_manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("Frozen parent changed")
    if sha(args.relaxed_features / "features.json") != frozen["features_sha256"] or sha(args.relaxed_features / "legacy_predictions.json") != frozen["baseline_predictions_sha256"]:
        raise ValueError("Frozen relaxed inference changed")
    reference = PuReference(args.reference)
    if reference.metadata["manifest_sha256"] != frozen["manifest_sha256"]:
        raise ValueError("Reference was not fitted on the frozen experiment")
    raw_features = {r["id"]: r for r in features["records"] if r["status"] == "success"}
    raw_old = {r["id"]: r for r in old["predictions"]}
    relaxed_features = {r["id"]: r for r in load(args.relaxed_features / "features.json")["records"] if r["status"] == "success"}
    relaxed_old = {r["id"]: r for r in load(args.relaxed_features / "legacy_predictions.json")["predictions"]}
    records, failures = [], []
    for source in manifest["records"]:
        name = source["id"]
        result = {k: source[k] for k in ["id", "observed_label", "group_id", "source", "source_subtype"]}
        try:
            if source["status"] != "success":
                raise ValueError(source["error"])
            r, o = raw_features[name], raw_old[name]
            if r["cif_sha256"] != source["cif_sha256"] or o["bag"] != 100:
                raise ValueError("Wrong raw geometry or incomplete legacy model")
            predictions = {}
            for kind, f, legacy in [("raw", r, o), ("relaxed", relaxed_features[name], relaxed_old[name])]:
                names = features["feature_names"]
                if names != reference.metadata["base_feature_names"]:
                    raise ValueError("Feature schema differs")
                pu = reference.predict(f["features"], names, legacy["CLscore"], legacy["ensemble_std"])
                predictions[kind] = {"legacy_CLscore": legacy["CLscore"], "PU_reference": pu["score"],
                                     "out_of_domain": pu["applicability_domain"]["out_of_domain"],
                                     "domain_distance": pu["applicability_domain"]["distance_5nn_standardized_rms"]}
            records.append(dict(result, **predictions))
        except (KeyError, ValueError) as exc:
            failures.append(dict(result, error=type(exc).__name__ + ": " + str(exc)))
    labels = np.array([r["observed_label"] for r in records])
    total_p = sum(r["observed_label"] == 1 for r in manifest["records"])
    thresholds = {"legacy_CLscore": selection["baseline_validation"]["threshold"],
                  "PU_reference": selection["selected"]["metrics"]["threshold"]}
    report = {"scope": manifest["task"], "tuning": "none; original validation thresholds, same locked model",
              "coverage": {"all_test": len(manifest["records"]), "paired_scored": len(records), "P_paired": int((labels == 1).sum()),
                           "U_paired": int((labels == 0).sum()), "P_all_test": total_p, "U_all_test": len(manifest["records"]) - total_p},
              "geometry": {}, "metadata_sha256": reference.metadata_sha256,
              "input_sha256": {str(p): sha(p) for p in [args.data / "manifest.json", args.features / "features.json", args.features / "legacy_predictions.json", args.benchmark / "validation_selection.json"]},
              "program_sha256": sha(Path(__file__)),
              "limitations": ["Post-result diagnostic on already observed test identities, not a new blind benchmark",
                              "Public raw availability strongly skews source coverage; only paired subset can be compared",
                              "Raw file means before QMOF DFT optimization, not guaranteed untouched experimental geometry",
                              "P/U does not identify true synthesis failures; no calibrated success probabilities",
                              "Few publicly available positives limit precision; group bootstrap cannot repair availability bias",
                              "Do not tune model, thresholds or applicability cutoff using these results"]}
    for kind in ["relaxed", "raw"]:
        report["geometry"][kind] = {model: metrics(labels, np.array([r[kind][model] for r in records]), threshold)
                                      for model, threshold in thresholds.items()}
        report["geometry"][kind]["domain"] = {"P_out_of_domain": sum(r[kind]["out_of_domain"] for r in records if r["observed_label"] == 1),
                                                  "U_out_of_domain": sum(r[kind]["out_of_domain"] for r in records if r["observed_label"] == 0)}
        eligible = np.array([not r[kind]["out_of_domain"] for r in records])
        selected = scores_pu = np.array([r[kind]["PU_reference"] for r in records]) >= thresholds["PU_reference"]
        report["geometry"][kind]["operational_domain_filter"] = {
            "P_eligible": int((eligible & (labels == 1)).sum()), "U_eligible": int((eligible & (labels == 0)).sum()),
            "P_coverage": float(eligible[labels == 1].mean()), "U_coverage": float(eligible[labels == 0].mean()),
            "P_selected_and_eligible_fraction": float((selected & eligible)[labels == 1].mean()),
            "U_selected_and_eligible_fraction": float((selected & eligible)[labels == 0].mean()),
            "scope": "Paired public subset only; rejection is abstention, not a negative synthesis label"}
    # Shared groups and sampled indices for each bootstrap keep both predictors
    # and geometries paired. This quantifies this subset, not missing structures.
    groups = np.array([r["group_id"] for r in records]); unique = np.unique(groups)
    group_indices = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(20261111)
    deltas = {"raw_PU_minus_legacy_AUC": [], "raw_minus_relaxed_PU_AUC": []}
    scores = {(kind, model): np.array([r[kind][model] for r in records]) for kind in ["raw", "relaxed"] for model in thresholds}
    for _ in range(2000):
        idx = np.concatenate([group_indices[i] for i in rng.integers(0, len(unique), len(unique))])
        if len(set(labels[idx])) != 2:
            continue
        raw = roc_auc_score(labels[idx], scores["raw", "PU_reference"][idx])
        deltas["raw_PU_minus_legacy_AUC"].append(raw - roc_auc_score(labels[idx], scores["raw", "legacy_CLscore"][idx]))
        deltas["raw_minus_relaxed_PU_AUC"].append(raw - roc_auc_score(labels[idx], scores["relaxed", "PU_reference"][idx]))
    report["paired_group_bootstrap"] = {k: {"valid": len(v), "CI95": np.percentile(v, [2.5, 97.5]).tolist()} for k, v in deltas.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [("metrics.json", report), ("predictions.json", records), ("unavailable_or_failed.json", failures)]:
        (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
