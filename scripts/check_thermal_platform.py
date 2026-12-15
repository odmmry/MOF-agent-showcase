"""Validate frozen descriptor gates and ANN replay; retain native-platform sensitivity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform


def descriptor_checks(predictions, reference, gates):
    expected = {r["name"]: r for r in reference["records"]}
    actual = {r.get("name"): r for r in predictions}
    failures, rows = [], []
    if set(actual) != set(expected) or len(actual) != len(predictions):
        failures.append("Candidate identities differ from frozen fixtures")
    for name, prior in expected.items():
        current = actual.get(name, {})
        errors = []
        if current.get("status") != "success":
            errors.append("Candidate failed: " + str(current.get("error", "missing output")))
        if current.get("cif_sha256") != prior["cif_sha256"]:
            errors.append("CIF hash differs")
        features = current.get("features", {})
        if (set(features) != set(reference["feature_names"]) or current.get("matched_features") != gates["features_per_candidate"] or
                current.get("feature_count") != gates["features_per_candidate"] or current.get("imputed_features") != []):
            errors.append("Feature coverage or imputation contract failed")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in features.values()):
            errors.append("Non-finite or nonnumeric feature")
        temperature = current.get("thermal_stability_C")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
            errors.append("Non-finite or missing ANN temperature")
        row = {"name": name, "status": "failed" if errors else "success", "errors": errors}
        if not errors:
            rac = {k: abs(features[k] - prior["features"][k]) for k in features if k not in prior["geometry_fields"]}
            geometry = {k: abs(features[k] - prior["features"][k]) / reference["training_scales"][k]
                        for k in features if k in prior["geometry_fields"]}
            worst_rac, worst_geo = max(rac, key=rac.get), max(geometry, key=geometry.get)
            row.update(RAC_max_absolute_difference=rac[worst_rac], RAC_worst_feature=worst_rac,
                       geometry_max_training_standard_deviations=geometry[worst_geo], geometry_worst_feature=worst_geo,
                       raw_CIF_ANN_temperature_delta_C=current["thermal_stability_C"] - prior["ANN_temperature_C"])
            if rac[worst_rac] > gates["RAC_max_absolute_difference"]:
                row["errors"].append("RAC numerical gate exceeded")
            if geometry[worst_geo] > gates["geometry_max_training_standard_deviations"]:
                row["errors"].append("Geometry sensitivity gate exceeded")
            row["status"] = "failed" if row["errors"] else "success"
        failures.extend(name + ": " + error for error in row["errors"])
        rows.append(row)
    return rows, failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("data/reference/thermal_platform_reference.json"))
    p.add_argument("--protocol", type=Path, default=Path("data/reference/thermal_platform_protocol.json"))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    reference, protocol = json.loads(args.reference.read_text()), json.loads(args.protocol.read_text())
    predictions = json.loads(args.predictions.read_text())
    rows, failures = descriptor_checks(predictions, reference, protocol["gates"])
    manifest = json.loads((args.runtime / "assets.json").read_text())
    resource_failures = []
    for name, expected in reference["common_resources_sha256"].items():
        if hashlib.sha256((args.runtime / name).read_bytes()).hexdigest() != expected:
            resource_failures.append("Frozen model/training resource mismatch: " + name)
    failures.extend(resource_failures)
    # ANN replay uses frozen reference vectors and is independent of whether
    # native descriptor generation succeeded on this platform.
    if not resource_failures:
        from mof_agent.thermal import ThermalPredictor
        model = ThermalPredictor(args.runtime)
        for row, prior in zip(rows, reference["records"]):
            values = model.np.asarray([[prior["features"][k] for k in model.names]])
            scaled = model.x_scaler.transform(values).astype("float32")
            prediction = float(model.y_scaler.inverse_transform(model.model(scaled, training=False).numpy())[0, 0])
            difference = abs(prediction - prior["ANN_temperature_C"])
            row["identical_feature_ANN_difference_C"] = difference
            if difference > protocol["gates"]["ANN_identical_feature_vector_max_difference_C"]:
                failures.append(row["name"] + ": ANN same-feature implementation gate exceeded")
                row["status"] = "failed"
                row["errors"].append("ANN same-feature implementation gate exceeded")
    result = {"status": "failed" if failures else "success", "platform": platform.platform(),
              "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
              "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "native_source": manifest["zeopp_source"],
              "native_sha256": manifest["resources"].get("bin/network.native", manifest["resources"]["bin/network"]),
              "launcher_sha256": manifest["resources"]["bin/network"],
              "random_policy": manifest.get("random_policy", {"name": "platform-native", "experimental": False}),
              "rows": rows, "failures": failures,
              "scope": "Frozen five-fixture descriptor/ANN implementation checks, not accuracy, all-platform or all-MOF validation"}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("MOF_THERMAL_AUDIT:" + json.dumps(result, allow_nan=False))
    print("MOF_THERMAL_PREDICTIONS:" + json.dumps(predictions, allow_nan=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
