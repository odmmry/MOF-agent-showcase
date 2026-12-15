"""Recompute every frozen thermal test CIF; no refitting, threshold or model selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.thermal import ThermalPredictor


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "benchmark", "runtime", "enhancement", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source_csv = args.benchmark / "test_predictions.csv"
    rows = list(csv.DictReader(source_csv.open()))
    if sha(args.archive) != "9a15ac96a3c13deba532b0be2d1b9d528580578b6e33f516a8b824e1bf5e2340":
        raise ValueError("Unrecognized CoRE 2019 archive")
    protocol = {"scope": "Post-result full-CIF pipeline audit of the fixed 626/592 thermal test, not a new blind holdout",
                "fitting": "none", "input_selection": "all fixed test IDs, exact ASR archive basename; no replacements",
                "source": "https://zenodo.org/records/3528250", "license": "CC-BY-4.0",
                "archive_sha256": sha(args.archive), "test_csv_sha256": sha(source_csv),
                "selection_sha256": sha(args.benchmark / "selection.json"),
                "runtime_assets_sha256": sha(args.runtime / "assets.json"),
                "enhancement_metadata_sha256": sha(args.enhancement / "metadata.json"),
                "program_sha256": sha(Path(__file__)), "thermal_program_sha256": sha(Path(__file__).resolve().parents[1] / "mof_agent/thermal.py"),
                "count": len(rows), "primary_count": sum(r["in_primary_test"] == "True" for r in rows),
                "limits": ["Published test identities already observed; no test-based retuning",
                           "Exact ASR ID does not prove identity of original experimental sample/activation conditions",
                           "Failed structures remain in coverage denominator; scored metrics are conditional on successful descriptors",
                           "Existing DOI/topology overlap and interval calibration limitations remain"]}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol_before_inference.json", protocol)
    cifs = args.output / "cifs"; cifs.mkdir()
    records = []
    with tarfile.open(args.archive) as archive:
        members = {}
        for member in archive:
            if member.isfile() and member.name.endswith(".cif"):
                name = Path(member.name).stem
                if name in members:
                    raise ValueError("Ambiguous ASR basename")
                members[name] = member
        for row in rows:
            record = {"id": row["id"], "target_C": float(row["target_C"]), "in_primary_test": row["in_primary_test"] == "True",
                      "published_descriptor_legacy_C": float(row["legacy_ann_C"]), "published_descriptor_selected_C": float(row["selected_C"]),
                      "status": "unavailable"}
            if row["id"] in members:
                member = members[row["id"]]
                payload = archive.extractfile(member).read()
                (cifs / (row["id"] + ".cif")).write_bytes(payload)
                record.update(status="prepared", archive_member=member.name, cif_sha256=hashlib.sha256(payload).hexdigest())
            records.append(record)
    save(args.output / "manifest_before_inference.json", records)
    model = ThermalPredictor(args.runtime, args.enhancement)
    started = time.monotonic()
    for index, record in enumerate(records):
        if record["status"] == "prepared":
            result = model.predict(cifs / (record["id"] + ".cif"), args.output / "results" / record["id"])
            record.update(status=result["status"], error=result.get("error"), warnings=result.get("warnings", []))
            if result["status"] == "success":
                record.update(legacy_C=result["legacy_thermal_stability_C"], selected_C=result["thermal_stability_C"],
                              empirical_interval_C=result.get("uncertainty", {}).get("empirical_interval_C"),
                              out_of_domain=result["applicability_domain"]["out_of_domain"],
                              domain_distance=result["applicability_domain"]["distance"])
        save(args.output / "progress.json", {"status": "running", "processed": index + 1, "total": len(records),
                                              "elapsed_seconds": time.monotonic() - started,
                                              "records": records[:index + 1]})
        if (index + 1) % 10 == 0:
            print("Thermal CIF audit", index + 1, "/", len(records), "seconds", round(time.monotonic() - started, 1), flush=True)
    report = {"protocol": protocol, "results": {}}
    for scope in ["official_test", "primary_test"]:
        drawn = [r for r in records if scope == "official_test" or r["in_primary_test"]]
        scored = [r for r in drawn if r["status"] == "success"]
        summary = {"drawn": len(drawn), "scored": len(scored), "coverage": len(scored) / len(drawn)}
        if scored:
            target = np.array([r["target_C"] for r in scored])
            for model_name in ["legacy", "selected"]:
                error = np.array([r[model_name + "_C"] for r in scored]) - target
                descriptor_error = np.array([r["published_descriptor_" + model_name + "_C"] for r in scored]) - target
                summary[model_name] = {"MAE_C": float(abs(error).mean()), "RMSE_C": float(np.sqrt((error**2).mean())),
                                       "published_descriptor_same_subset_MAE_C": float(abs(descriptor_error).mean())}
            summary["out_of_domain"] = sum(r["out_of_domain"] for r in scored)
            summary["warnings"] = sum(bool(r["warnings"]) for r in scored)
            delta = np.abs(np.array([r["legacy_C"] for r in scored]) - target) - np.abs(np.array([r["selected_C"] for r in scored]) - target)
            rng = np.random.default_rng(20261111)
            bs = [float(delta[rng.integers(0, len(delta), len(delta))].mean()) for _ in range(2000)]
            summary["paired_structure_MAE_reduction_C"] = {"mean": float(delta.mean()), "CI95": np.percentile(bs, [2.5, 97.5]).tolist(),
                                                           "caveat": "Per-structure bootstrap, not DOI/topology-independent"}
        report["results"][scope] = summary
    save(args.output / "predictions.json", records)
    save(args.output / "metrics.json", report)
    save(args.output / "progress.json", {"status": "complete", "processed": len(records), "total": len(records),
                                          "elapsed_seconds": time.monotonic() - started})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
