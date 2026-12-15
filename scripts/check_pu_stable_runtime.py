"""Qualify a diagnostic stable P/U artifact on frozen vectors and 21 real CIFs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_reference import PuReference
from mof_agent.pu_migration import numeric_model_hash, runtime_parity_passed
from mof_agent.synth import SynthPredictor
from scripts.migrate_pu_stable import inputs, checked_fit


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--original-features", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/pu_stable_migration_v1.json")
    parser.add_argument("--parity-protocol", type=Path, default=ROOT / "configs/pu_stable_runtime_parity_v1.json")
    parser.add_argument("--output", type=Path, required=True, help="Existing frozen fit/audit directory")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="New raw-CIF result directory")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    protocol, manifest, records, ordered, x, cache, baseline, names = inputs(args)
    fit_protocol, frozen = checked_fit(args)
    parity_protocol = json.loads(args.parity_protocol.read_text())
    expected = {r["id"]: r for r in json.loads((args.output / "test_predictions.json").read_text())}
    model = PuReference(args.artifact, allow_diagnostic=True)
    if not model.metadata["diagnostic_only"]:
        raise ValueError("Qualify the staging artifact before exporting a normal deployment artifact")
    if model.metadata["manifest_sha256"] != protocol["manifest_sha256"]:
        raise ValueError("Staging artifact has a different frozen source")
    source_files = [Path(__file__), ROOT / "scripts/migrate_pu_stable.py", *sorted((ROOT / "mof_agent").glob("*.py"))]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in source_files}
    baseline_by_id = {r["id"]: r for r in baseline["predictions"]}
    feature_by_id = {r["id"]: r for r in cache["records"]}
    positions = {name: i for i, name in enumerate(ordered)}
    differences, domain_differences = [], []
    for name, prior in expected.items():
        vector = x[positions[name], :len(cache["feature_names"])]
        component = baseline_by_id[name]
        result = model.predict(vector, cache["feature_names"], component["CLscore"], component["ensemble_std"])
        differences.append(abs(result["score"] - prior["stable_PU_score"]))
        domain_differences.append(abs(result["applicability_domain"]["distance_5nn_standardized_rms"] - prior["domain_distance"]))
    report = {"status": "running", "numeric_vectors_checked": len(differences),
              "numeric_max_score_difference": max(differences), "numeric_max_domain_difference": max(domain_differences),
              "numeric_model_sha256": numeric_model_hash(model.metadata["logistic"]),
              "domain_sha256": model.metadata["resources_sha256"]["domain.npz"],
              "backbone_assets_sha256": model.metadata["backbone_assets_sha256"],
              "staging_metadata_sha256": model.metadata_sha256, "parity_protocol_sha256": sha(args.parity_protocol),
              "program_sha256": sources, "program_sources_unchanged": True,
              "scope": "Frozen deployment-vector and exposed-case implementation regression, not new accuracy or permutation invariance", "rows": []}
    args.work.mkdir(parents=True, exist_ok=False)
    predictor = SynthPredictor(args.runtime, bag=100, pu_reference=args.artifact, graph_policy="stable-v1", allow_diagnostic_reference=True)
    for case in parity_protocol["records"]:
        name = case["id"]
        row = {"id": name, "cif_sha256": case["cif_sha256"], "status": "failed"}
        try:
            cif = args.data / "cifs" / (name + ".cif")
            if sha(cif) != case["cif_sha256"] or records[name]["cif_sha256"] != case["cif_sha256"]:
                raise ValueError("Frozen runtime CIF differs")
            result = predictor.predict(cif, args.work / name)
            reference = result.get("mof_pu_reference", {})
            if result["status"] != "success" or reference.get("status") != "success":
                raise ValueError("Actual raw-CIF reference failed: " + str(reference.get("error", result.get("error"))))
            if reference.get("ranking_eligible") is not False or reference.get("diagnostic_only") is not True:
                raise ValueError("Staging artifact unexpectedly became eligible for decisions")
            prior = expected[name]
            normalized = feature_by_id[name]["tool_cif_sha256"]
            row.update(status="success", score_difference=abs(reference["score"] - prior["stable_PU_score"]),
                domain_distance_difference=abs(reference["applicability_domain"]["distance_5nn_standardized_rms"] - prior["domain_distance"]),
                domain_flag_matches=reference["applicability_domain"]["out_of_domain"] == prior["out_of_domain"],
                normalized_input_matches=(reference["normalized_cif_sha256"] == normalized and
                    reference["input_ensemble"].get("cif_sha256") == normalized),
                primary_CLscore=result["CLscore"], reference_score=reference["score"])
        except Exception as exc:
            row["error"] = type(exc).__name__ + ": " + str(exc)
        report["rows"].append(row)
        report["program_sources_unchanged"] = all(sha(ROOT / name) == digest for name, digest in sources.items())
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.report)
        print("Runtime parity", len(report["rows"]), "/", len(parity_protocol["records"]), row["status"], flush=True)
    report["status"] = "success" if runtime_parity_passed(report, parity_protocol, len(expected)) else "failed"
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("MOF_PU_STABLE_PARITY:" + json.dumps(report, allow_nan=False), flush=True)
    if report["status"] != "success":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
