"""Verify actual offline integration output, including invalid-input isolation."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, required=True)
    parser.add_argument("--enhancement", type=Path, required=True)
    parser.add_argument("--random-policy", required=True)
    parser.add_argument("--expected-candidates", type=int, default=2)
    parser.add_argument("--expected-invalid", type=int, default=0)
    parser.add_argument("--expected-order", nargs="+", help="Optional fixture filename stems, not an accuracy target")
    args = parser.parse_args()
    result = json.loads(args.assessment.read_text())
    enhancement = json.loads((args.enhancement / "metadata.json").read_text())
    failures, rows = [], []
    expected_status = "partial" if args.expected_invalid else "success"
    if (result["status"] != expected_status or result["failed_tools"] or result["llm_mode"] != "off" or
            len(result["candidates"]) != args.expected_candidates):
        failures.append("Batch status, count, offline mode or worker isolation contract failed")
    source = args.assessment.parent / result["program_source_directory"]
    for filename, digest in result["program_sha256"].items():
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != digest:
            failures.append("Captured source mismatch: " + filename)
    invalid_ids = []
    for candidate in result["candidates"]:
        synthesis, thermal = candidate["synth"], candidate["thermal"]
        if candidate["priority"]["grade"] == "D":
            invalid_ids.append(candidate["id"])
            if (thermal.get("thermal_stability_C") is not None or synthesis.get("CLscore") is not None or
                    thermal["status"] != "not_run" or synthesis["status"] != "not_run"):
                failures.append("Invalid input leaked model outputs: " + candidate["id"])
            rows.append({"id": candidate["id"], "invalid_input_retained": True, "grade": "D"})
            continue
        if (synthesis["status"] != "success" or synthesis.get("bag") != 100 or synthesis.get("graph_policy") != "stable-v1" or
                thermal["status"] != "success" or thermal.get("matched_features") != 148 or thermal.get("imputed_features") != [] or
                thermal.get("geometry_random_policy", {}).get("name") != args.random_policy or
                thermal.get("model") != "legacy-ann+catboost-v1" or candidate["llm"]["status"] != "disabled"):
            failures.append("Configured science/offline contract failed: " + candidate["id"])
        if thermal.get("enhancement_provenance", {}).get("artifact_sha256") != enhancement["artifact_sha256"]:
            failures.append("Worker used a different thermal artifact: " + candidate["id"])
        if thermal.get("reconstruction_provenance") != enhancement.get("reconstruction_provenance"):
            failures.append("Worker lost reconstruction provenance: " + candidate["id"])
        temperature = thermal.get("thermal_stability_C")
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature):
            failures.append("Non-finite temperature: " + candidate["id"])
        interval = thermal.get("uncertainty", {}).get("empirical_interval_C", [])
        if len(interval) != 2 or abs((interval[1] - interval[0]) / 2 - enhancement["interval_radius_C"]) > 1e-8:
            failures.append("Frozen interval radius changed: " + candidate["id"])
        for key in ["synth", "thermal"]:
            if candidate[key].get("cif_sha256") != candidate["structure"].get("cif_sha256"):
                failures.append("Wrong candidate tool output: " + candidate["id"])
        if not candidate.get("retrieved_cases") or not candidate.get("evidence") or not candidate["priority"].get("ranking_basis"):
            failures.append("Missing retrieved evidence or ranking rationale: " + candidate["id"])
        rows.append({"id": candidate["id"], "name": candidate["display_name"], "grade": candidate["priority"]["grade"],
                     "CLscore": synthesis.get("CLscore"), "thermal_C": temperature, "matched_features": thermal.get("matched_features"),
                     "retrieved_cases": len(candidate.get("retrieved_cases", [])), "llm": candidate["llm"]["status"]})
    if len(invalid_ids) != args.expected_invalid or set(result["failed_candidates"]) != set(invalid_ids):
        failures.append("Failed/invalid candidates were dropped or misreported")
    if sorted(c["priority"]["rank"] for c in result["candidates"]) != list(range(1, args.expected_candidates + 1)):
        failures.append("Candidate ranks are not a complete permutation")
    if args.expected_order and [Path(c["input_path"]).stem for c in result["candidates"]] != args.expected_order:
        failures.append("Fixture risk-order regression: configuration notice masked a chemistry warning")
    report = (args.assessment.parent / "report.md").read_text()
    summary = {"status": "failed" if failures else "success", "rows": rows, "failures": failures,
               "scope": "Configured offline science, retrieval, ranking, source capture and report; no live LLM or optional MOFChecker"}
    print("MOF_AGENT_SMOKE:" + json.dumps(summary, allow_nan=False))
    print("MOF_AGENT_ASSESSMENT:" + json.dumps(result, allow_nan=False))
    print("MOF_AGENT_REPORT_JSON:" + json.dumps(report))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
