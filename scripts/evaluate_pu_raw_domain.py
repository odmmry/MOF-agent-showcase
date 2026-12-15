"""Evaluate a frozen raw-domain calibration once; failed gates never promote it."""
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
from calibrate_pu_raw_domain import cached, load, sha


def gate_results(report, gate):
    coverage = report["coverage"]
    operation = report["augmented_domain_operation"]
    return {
        "enough_P": coverage["P_scored"] >= gate["minimum_P_scored"],
        "enough_U": coverage["U_scored"] >= gate["minimum_U_scored"],
        "P_domain_coverage": operation["P_domain_coverage_all_drawn"] >= gate["minimum_P_domain_coverage"],
        "U_domain_coverage": operation["U_domain_coverage_all_drawn"] >= gate["minimum_U_domain_coverage"],
        "P_selected_and_eligible": operation["P_selected_and_eligible_all_drawn"] >= gate["minimum_P_selected_and_eligible_fraction"],
        "U_selected_and_eligible": operation["U_selected_and_eligible_all_drawn"] <= gate["maximum_U_selected_and_eligible_fraction"],
        "source_AUC_improvement": report["paired_group_AUC_difference"]["CI95"][0] > gate["new_minus_legacy_source_AUC_group_bootstrap_CI95_lower"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "features", "calibration", "original-reference", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    freeze = load(args.calibration / "calibration_freeze.json")
    if freeze["diagnostic_metadata_sha256"] != sha(args.calibration / "metadata.json") or freeze["domain_resource_sha256"] != sha(args.calibration / "domain.npz"):
        raise ValueError("Calibrated domain changed")
    if freeze["holdout_manifest_sha256"] != sha(args.data / "manifest.json"):
        raise ValueError("Holdout manifest changed")
    for path, digest in freeze["inputs_sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError("Frozen development inputs changed")
    original = PuReference(args.original_reference)
    if original.metadata_sha256 != freeze["source_metadata_sha256"]:
        raise ValueError("Original coefficient artifact changed")
    calibrated = PuReference(args.calibration, allow_diagnostic=True)
    if not calibrated.metadata["diagnostic_only"]:
        raise ValueError("Holdout must be evaluated before promoting any artifact")
    fingerprint = hashlib.sha256(json.dumps(calibrated.metadata["logistic"], sort_keys=True).encode()).hexdigest()
    if fingerprint != freeze["coefficient_fingerprint_sha256"] or calibrated.metadata["logistic"] != original.metadata["logistic"]:
        raise ValueError("Predictive coefficients were changed")
    manifest, names, rows = cached(args.data, args.features)
    if manifest["protocol_sha256"] != freeze["protocol_sha256"]:
        raise ValueError("Holdout protocol mismatch")
    records = []
    for source, features, old in rows:
        prior = original.predict(features, names, old["CLscore"], old["ensemble_std"])
        updated = calibrated.predict(features, names, old["CLscore"], old["ensemble_std"])
        if abs(prior["score"] - updated["score"]) > 1e-12:
            raise ValueError("Domain calibration changed prediction values")
        records.append({k: source.get(k) for k in ["id", "observed_label", "group_id", "source_subtype", "known_DOI_shared_with_development"]})
        records[-1].update(legacy=old["CLscore"], PU_reference=updated["score"], original_out_of_domain=prior["applicability_domain"]["out_of_domain"],
                           augmented_out_of_domain=updated["applicability_domain"]["out_of_domain"],
                           original_distance=prior["applicability_domain"]["distance_5nn_standardized_rms"],
                           augmented_distance=updated["applicability_domain"]["distance_5nn_standardized_rms"])
    labels = np.array([r["observed_label"] for r in records]); p, u = labels == 1, labels == 0
    total_p = sum(r["observed_label"] == 1 for r in manifest["records"]); total_u = len(manifest["records"]) - total_p
    old, new = (np.array([r[key] for r in records]) for key in ["legacy", "PU_reference"])
    eligible = ~np.array([r["augmented_out_of_domain"] for r in records])
    prior_eligible = ~np.array([r["original_out_of_domain"] for r in records])
    selected = new >= freeze["thresholds"]["new"]
    report = {"scope": manifest["task"], "holdout_manifest_sha256": sha(args.data / "manifest.json"),
              "calibration_freeze_sha256": sha(args.calibration / "calibration_freeze.json"), "diagnostic_metadata_sha256": calibrated.metadata_sha256,
              "program_sha256": sha(Path(__file__)), "feature_cache_sha256": sha(args.features / "features.json"),
              "baseline_cache_sha256": sha(args.features / "legacy_predictions.json"),
              "coverage": {"drawn": len(manifest["records"]), "scored": len(records), "P_drawn": total_p, "U_drawn": total_u,
                           "P_scored": int(p.sum()), "U_scored": int(u.sum())},
              "legacy": metrics(labels, old, freeze["thresholds"]["legacy"], total_p, total_u),
              "fixed_V2_predictor": metrics(labels, new, freeze["thresholds"]["new"], total_p, total_u),
              "original_domain_coverage": {"P_all_drawn": float((prior_eligible & p).sum() / total_p), "U_all_drawn": float((prior_eligible & u).sum() / total_u)},
              "augmented_domain_operation": {"P_domain_coverage_all_drawn": float((eligible & p).sum() / total_p),
                                              "U_domain_coverage_all_drawn": float((eligible & u).sum() / total_u),
                                              "P_selected_and_eligible_all_drawn": float((selected & eligible & p).sum() / total_p),
                                              "U_selected_and_eligible_all_drawn": float((selected & eligible & u).sum() / total_u)},
              "limits": freeze["protocol"]["limits"], "tuning": "none on this holdout; coefficients and development-calibrated thresholds/domain frozen"}
    groups = np.array([r["group_id"] for r in records]); index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(freeze["protocol"]["seed"]); differences = []
    for _ in range(freeze["protocol"]["bootstrap_replicates"]):
        sample = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        if len(set(labels[sample])) == 2:
            differences.append(float(roc_auc_score(labels[sample], new[sample]) - roc_auc_score(labels[sample], old[sample])))
    report["paired_group_AUC_difference"] = {"groups": len(index), "valid": len(differences),
                                            "CI95": np.percentile(differences, [2.5, 97.5]).tolist()}
    report["deployment_gates"] = gate_results(report, freeze["protocol"]["deployment_gates"])
    report["deployment_passed"] = all(report["deployment_gates"].values())
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in [("metrics.json", report), ("predictions.json", records)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
