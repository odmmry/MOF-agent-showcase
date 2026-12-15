"""Replay saved evidence into the explanation layer; never rerun or rescore science."""
import argparse
import hashlib
import json
from pathlib import Path

from mof_agent import llm


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(payload, candidate):
    if payload is None:
        return {"status": "not_available"}
    try:
        llm.validate_explanation(payload, candidate, candidate["evidence"])
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__,
                "error_code": getattr(exc, "code", type(exc).__name__)}
    return {"status": "accepted"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-ids", nargs="+")
    parser.add_argument("--live", action="store_true", help="Make new configured LLM API calls on saved evidence")
    parser.add_argument("--response-format", choices=["json_schema", "json_object", "text"], default="text")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.assessment.read_bytes()
    original = json.loads(source)
    fields = ["id", "display_name", "metadata", "priority", "structure", "structure_checks", "synth", "thermal",
              "metadata_conflicts", "rule_conflicts", "case_conflicts", "confirmed_synthesis_support", "evidence", "llm"]
    candidates = [{key: candidate[key] for key in fields if key in candidate} for candidate in original["candidates"]
                  if not args.candidate_ids or candidate["id"] in args.candidate_ids]
    if not candidates or (args.candidate_ids and set(args.candidate_ids) != {c["id"] for c in candidates}):
        raise ValueError("Requested candidate identities do not match saved assessment")
    programs = {"llm.py": Path(llm.__file__), "audit_evidence_disclosures.py": Path(__file__)}
    program_bytes = {name: path.read_bytes() for name, path in programs.items()}
    protocol = {"scope": "Mechanical evidence citation/judgment coverage, not semantic entailment, synthesis accuracy or expert relevance",
                "contract": llm.DISCLOSURE_CONTRACT, "science": "Saved facts only; no new structure analysis, model inference or ranking",
                "assessment_sha256": digest(source), "live": args.live, "response_format": args.response_format,
                "candidate_ids": [c["id"] for c in candidates],
                "program_sha256": {name: digest(data) for name, data in program_bytes.items()}}
    args.output.mkdir(parents=True)
    (args.output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    (args.output / "inputs.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (args.output / "source").mkdir()
    for name, data in program_bytes.items():
        (args.output / "source" / name).write_bytes(data)
    results = []
    for candidate in candidates:
        item = {"candidate_id": candidate["id"], "display_name": candidate["display_name"],
                "requirements": llm.disclosure_requirements(candidate, candidate["evidence"]),
                "original_audit": audit(candidate.get("llm", {}).get("explanation"), candidate)}
        if args.live:
            item["replay"] = llm.explain(candidate, candidate["evidence"], {
                "mode": "required", "response_format": args.response_format, "timeout_seconds": 120,
                "max_completion_tokens": 4096})
            item["replay_audit"] = audit(item["replay"].get("explanation"), candidate)
        results.append(item)
        (args.output / (candidate["id"] + ".json")).write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n")
    if args.assessment.read_bytes() != source or any(path.read_bytes() != program_bytes[name] for name, path in programs.items()):
        raise RuntimeError("Source assessment or executed program changed during audit; records remain diagnostic")
    summary = {"protocol": protocol, "candidates": len(results),
               "original": {status: sum(item["original_audit"]["status"] == status for item in results)
                            for status in ["accepted", "rejected", "not_available"]}}
    if args.live:
        summary["live"] = {"success": sum(item["replay"]["status"] == "success" for item in results),
                           "failed": sum(item["replay"]["status"] != "success" for item in results)}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))
    if args.live and summary["live"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
