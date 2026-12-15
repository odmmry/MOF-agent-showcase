"""Check frozen-vector deployment parity of a reconstructed thermal blend."""
import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--enhancement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    feature_path = ROOT / "data/reference/thermal_platform_reference.json"
    reference = json.loads((ROOT / "data/reference/thermal_fusion_reference.json").read_text())
    if hashlib.sha256(feature_path.read_bytes()).hexdigest() != reference["feature_reference_sha256"]:
        raise ValueError("Frozen feature vectors changed")
    features = {r["name"]: r for r in json.loads(feature_path.read_text())["records"]}
    protocol = json.loads((ROOT / "data/reference/thermal_rebuild_protocol.json").read_text())
    from mof_agent.thermal import ThermalPredictor
    model = ThermalPredictor(args.runtime, args.enhancement)
    rows, failures = [], []
    for prior in reference["records"]:
        vector = model.np.asarray([[features[prior["name"]]["features"][k] for k in model.names]])
        fusion, legacy, components = model.predict_vector(vector)
        differences = {"fusion_difference_C": abs(fusion - prior["fusion_C"]),
                       "legacy_ANN_difference_C": abs(legacy - prior["legacy_ANN_C"]),
                       "catboost_difference_C": abs(components["catboost_C"] - prior["components"]["catboost_C"])}
        passed = (all(math.isfinite(v) for v in differences.values()) and
                  differences["fusion_difference_C"] <= protocol["gates"]["frozen_vector_fusion_max_abs_difference_C"] and
                  differences["legacy_ANN_difference_C"] <= protocol["gates"]["frozen_vector_legacy_ANN_max_abs_difference_C"] and
                  differences["catboost_difference_C"] <= protocol["gates"]["training_vector_catboost_max_abs_difference_C"])
        rows.append(dict(name=prior["name"], status="success" if passed else "failed", **differences))
        if not passed:
            failures.append(prior["name"])
    result = {"status": "failed" if failures else "success", "rows": rows, "failures": failures,
              "enhancement_metadata_sha256": hashlib.sha256((args.enhancement / "metadata.json").read_bytes()).hexdigest(),
              "reconstruction": model.enhancement.get("reconstruction_provenance"),
              "scope": "Frozen feature-vector deployment replay only, not raw-CIF equality or accuracy"}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("MOF_THERMAL_FUSION:" + json.dumps(result, allow_nan=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
