"""Prepare and verify a real asymmetric CIF and its equivalent full P1 cell."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from mof_agent.bundle import verify_bundle

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/thermal_symmetry/mil53fe_asymmetric.cif"
FIXTURE_SHA256 = "5fa194909d7d99fb900878290017c86b2652009de17265f644975f0ec853f00a"


def prepare(directory):
    from pymatgen.core import Structure
    from mof_agent.cif_native import native_cif_text

    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Published CIF fixture identity changed")
    structure = Structure.from_file(FIXTURE)
    if len(structure) != 72 or not structure.is_ordered:
        raise ValueError("The full cell should contain 72 ordered sites")
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(FIXTURE, directory / "asymmetric.cif")
    (directory / "expanded.cif").write_text(native_cif_text(structure), encoding="utf-8")
    metadata = json.loads((ROOT / "reports/2026-11-20/fe-bdc-phase-evidence/metadata.json").read_text(encoding="utf-8"))
    documented_query = metadata["candidates"][0]
    entries = [dict(documented_query, path="asymmetric.cif", id="asymmetric"),
               {"path": "expanded.cif", "id": "expanded"}]
    (directory / "metadata.json").write_text(json.dumps({"candidates": entries}, ensure_ascii=False) + "\n", encoding="utf-8")


def check(directory):
    receipt = verify_bundle(directory)
    result = json.loads((directory / "assessment.json").read_text(encoding="utf-8"))
    candidates = {c["display_name"]: c for c in result["candidates"]}
    if result["status"] != "success" or len(result["candidates"]) != 2 or set(candidates) != {"asymmetric", "expanded"}:
        raise ValueError("Comparison needs two successful candidates")
    asym, expanded = candidates["asymmetric"], candidates["expanded"]
    before, after = asym["thermal"], expanded["thermal"]
    retry = before.get("input_preprocessing") or {}
    if (retry.get("kind") != "rac_symmetry_expansion" or retry.get("status") != "descriptors_success" or
            retry.get("full_cell_sites") != 72 or not retry.get("original_rac_returncode") or
            retry.get("original_cif_sha256") != FIXTURE_SHA256 or
            retry.get("tool_cif_sha256") != expanded["structure"]["cif_sha256"] or after.get("input_preprocessing")):
        raise ValueError("Original CIF did not recover with the same explicit P1 input")
    if (before["status"] != "success" or after["status"] != "success" or before.get("matched_features") != 148 or
            len(before["features"]) != 148 or before["features"] != after["features"] or
            before["thermal_stability_C"] != after["thermal_stability_C"] or
            before["uncertainty"] != after["uncertainty"]):
        raise ValueError("Recovered heat descriptors, temperature or interval differ from explicit P1")
    expected_cases = {"S-6": ("reported_mixed_phases", "match_on_provided_fields"),
                      "S-5": ("reported_phase_pure", "different_fields")}
    cases = {}
    for item in asym["retrieved_cases"]:
        if item["id"].startswith("darus.fe-bdc."):
            observation = item["record"]["observation"]
            cases[item["record"]["source"]["record_id"]] = (observation["kind"], item["similarity"]["condition_scope"])
    if (cases != expected_cases or asym["confirmed_synthesis_support"] or
            any(item["id"].startswith("darus.fe-bdc.") for item in expanded["retrieved_cases"])):
        raise ValueError("Historical phases did not stay limited to the declared material and condition scope")
    report = (directory / "report.md").read_text(encoding="utf-8")
    if any(fragment not in report for fragment in ("索引越界", "来源报告混相", "来源报告相纯")):
        raise ValueError("Report lacks the recovered thermal input or literature phase evidence")
    return {
        "status": "success", "site_count": retry["full_cell_sites"],
        "random_policy": before["geometry_random_policy"]["name"],
        "full_cell_input_sha256": retry["tool_cif_sha256"], "symmetric_input_sha256": FIXTURE_SHA256,
        "features_identical": 148, "thermal_C": before["thermal_stability_C"],
        "temperature_empirical_interval_C": before["uncertainty"]["empirical_interval_C"],
        "case_outcomes": cases, "bundle_checked_files": receipt["checked_files"],
        "manifest_sha256": receipt["manifest_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="Directory for two CIFs and the documented query")
    group.add_argument("--check", type=Path, help="Completed assessment output directory")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        print("MOF_THERMAL_SYMMETRY:" + json.dumps(check(args.check), allow_nan=False))
