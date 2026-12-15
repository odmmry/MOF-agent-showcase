"""Compare real MOFChecker outputs with the frozen macOS control structures."""
import argparse
import json
from pathlib import Path

from mof_agent.bundle import verify_bundle
from mof_agent.mofcheck import CHECKS, validate_result

REFERENCE = Path(__file__).resolve().parents[1] / "reports/2026-11-12/mofchecker"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(records, expected):
    if set(records) != {row["name"] for row in expected}:
        raise ValueError("Unexpected MOFChecker control identities")
    comparisons = []
    for original in expected:
        name = original["name"]
        actual = validate_result(records[name], original["cif_sha256"])
        if actual["status"] != "success" or actual["checks"] != original["checks"]:
            raise ValueError(f"{name}: MOFChecker flags or input identity differ from frozen controls")
        comparisons.append({"name": name, "cif_sha256": actual["cif_sha256"],
                            "source_revision": actual["source_revision"], "version": actual["version"],
                            "identical_checks": len(CHECKS), "findings": actual["findings"]})
    return comparisons


def check_setup(predictions, negative):
    results = read(predictions)
    if len(results) != 2:
        raise ValueError("Setup must evaluate both published samples")
    records = {row["name"]: row for row in results}
    (control,) = read(REFERENCE / "synthetic-negative/checks.json")
    records[control["name"]] = read(negative)
    return {"status": "success", "fixed_controls": compare(records, read(REFERENCE / "bootstrap_checks.json") + [control])}


def check_assessment(directory):
    receipt = verify_bundle(directory)
    result = read(directory / "assessment.json")
    if result["status"] != "success" or result["llm_mode"] != "off" or len(result["candidates"]) != 2:
        raise ValueError("Combined test requires a successful two-CIF offline assessment")
    records = {}
    for candidate in result["candidates"]:
        if (candidate["synth"]["status"] != "success" or candidate["synth"]["bag"] != 100 or
                candidate["thermal"]["status"] != "success" or candidate["thermal"]["matched_features"] != 148):
            raise ValueError("A required science worker did not complete")
        tool = candidate["structure_checks"]
        if not any(fact["id"] == "structure-quality:" + candidate["id"] and fact["data"] == tool
                   for fact in candidate["evidence"]):
            raise ValueError("MOFChecker findings are missing from the assessment evidence")
        records[Path(candidate["input_path"]).stem] = tool
    report = (directory / "report.md").read_text(encoding="utf-8")
    if report.count("完成 11/11 项启发式检查") != 2:
        raise ValueError("Report is missing actual MOFChecker completion")
    return {"status": "success", "fixed_controls": compare(records, read(REFERENCE / "bootstrap_checks.json")),
            "core_count": receipt["checked_files"], "manifest_sha256": receipt["manifest_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path)
    mode.add_argument("--assessment", type=Path)
    parser.add_argument("--negative", type=Path)
    args = parser.parse_args()
    if args.assessment:
        print("MOFCHECKER_ASSESSMENT:" + json.dumps(check_assessment(args.assessment), ensure_ascii=False))
    elif args.negative:
        print(json.dumps(check_setup(args.predictions, args.negative), ensure_ascii=False))
    else:
        parser.error("--predictions also requires --negative")
