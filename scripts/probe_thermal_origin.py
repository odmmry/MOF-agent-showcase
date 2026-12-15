"""Test a fixed periodic origin shift on Zeo++ failures and fixed successful controls.

This diagnostic never alters production preprocessing or replaces old results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.thermal import ThermalPredictor
from mof_agent.cif_native import native_cif_text


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "runtime", "enhancement", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads((args.source / "predictions.json").read_text())
    failed = [r for r in previous if r["status"] == "failed" and "Zeo++" in r.get("error", "")]
    controls = sorted([r for r in previous if r["status"] == "success"], key=lambda r: hashlib.sha256(("origin-check-20261112:" + r["id"]).encode()).hexdigest())[:10]
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"scope": "Post-result numerical repair probe, not a new blind supervised benchmark",
                "origin_shift_fractional": [.125, .25, .375], "controls": [r["id"] for r in controls],
                "failures": [r["id"] for r in failed], "source_predictions_sha256": sha(args.source / "predictions.json"),
                "maximum_coordinate_roundtrip_error_A": 1e-8, "maximum_control_temperature_change_C": 5.,
                "maximum_control_descriptor_change_training_SD": .2,
                "program_sha256": sha(Path(__file__)), "runtime_assets_sha256": sha(args.runtime / "assets.json"),
                "enhancement_metadata_sha256": sha(args.enhancement / "metadata.json"),
                "fitting": "none; fixed shift and gates written before inference, retain unsuccessful probes"}
    (args.output / "protocol_before_inference.json").write_text(json.dumps(protocol, indent=2) + "\n")
    model = ThermalPredictor(args.runtime, args.enhancement)
    cifs = args.output / "cifs"; cifs.mkdir()
    records = []
    for row in controls + failed:
        path = args.source / "cifs" / (row["id"] + ".cif")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            original = Structure.from_file(path)
        shift = np.array(protocol["origin_shift_fractional"])
        translated = Structure(original.lattice, original.species, original.frac_coords + shift, to_unit_cell=True)
        target = cifs / (row["id"] + ".cif")
        target.write_text(native_cif_text(translated))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            roundtrip = Structure.from_file(target)
        if original.composition != roundtrip.composition or len(original) != len(roundtrip):
            raise ValueError("Origin shift changed chemical composition")
        difference = roundtrip.frac_coords - original.frac_coords - shift
        difference -= np.rint(difference)
        error = float(np.linalg.norm(difference @ original.lattice.matrix, axis=1).max())
        if error > protocol["maximum_coordinate_roundtrip_error_A"] or not np.allclose(original.lattice.matrix, roundtrip.lattice.matrix, atol=1e-10, rtol=0):
            raise ValueError("Periodically equivalent geometry not preserved")
        result = model.predict(target, args.output / "results" / row["id"])
        record = {"id": row["id"], "role": "control" if row in controls else "original_Zeo_failure", "status": result["status"],
                  "coordinate_error_A": error, "original_cif_sha256": sha(path), "shifted_cif_sha256": sha(target),
                  "error": result.get("error"), "warnings": result.get("warnings", [])}
        if result["status"] == "success":
            record.update(temperature_C=result["thermal_stability_C"], feature_count=result["matched_features"])
            if row["status"] == "success":
                old = json.loads((args.source / "results" / row["id"] / "result.json").read_text())
                diff = np.array([result["features"][k] - old["features"][k] for k in model.names])
                record.update(temperature_difference_C=abs(result["thermal_stability_C"] - old["thermal_stability_C"]),
                              maximum_descriptor_difference_training_SD=float(abs(diff / model.x_scaler.scale_).max()))
        records.append(record)
        (args.output / "predictions.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
        print(record["id"], record["role"], record["status"], flush=True)
    control_records = [r for r in records if r["role"] == "control"]
    passed = all(r["status"] == "success" and r["temperature_difference_C"] <= protocol["maximum_control_temperature_change_C"] and
                 r["maximum_descriptor_difference_training_SD"] <= protocol["maximum_control_descriptor_change_training_SD"] for r in control_records)
    summary = {"controls_passed": passed, "control_count": len(control_records), "original_failures": len(failed),
               "recovered": sum(r["role"] == "original_Zeo_failure" and r["status"] == "success" for r in records),
               "production_changed": False, "scope": protocol["scope"]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
