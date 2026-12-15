"""Check shipped evidence, derived source data, config and portable environment files."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.configuration import SEEDS
from mof_agent.knowledge import validate_record
from mof_agent.assessment import read_config
from scripts.build_fe_bdc_knowledge import build_fe_bdc_records
from scripts.build_mocof1_knowledge import build_mocof1_records
from scripts.build_synthesis_knowledge import build_records, build_campaign_records


def main():
    records, hashes = [], {}
    for filename in SEEDS:
        path = ROOT / filename
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        records.extend(validate_record(r) for r in rows)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Knowledge IDs are duplicated across shipped seed files")
    source = ROOT / "knowledge/sources/actmof"
    provenance = json.loads((source / "provenance.json").read_text())
    for filename, expected in provenance["files"].items():
        if hashlib.sha256((source / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Source snapshot manifest mismatch: " + filename)
    rebuilds = {
        "actmof_measured_cases.jsonl": build_records(source / "anchors_mof321.csv"),
        "actmof_campaign_cases.jsonl": build_campaign_records(source / "campaigns"),
        "darus_fe_bdc_cases.jsonl": build_fe_bdc_records(ROOT / "knowledge/sources/darus-fe-bdc/Fe-terephthalateRaw.csv"),
        "darus_mocof1_cases.jsonl": build_mocof1_records(ROOT / "knowledge/sources/darus-mocof1"),
    }
    for filename, rebuilt in rebuilds.items():
        actual = [json.loads(line) for line in (ROOT / "knowledge" / filename).read_text().splitlines() if line.strip()]
        if actual != rebuilt:
            raise ValueError("Derived measured evidence differs from pinned source: " + filename)
    read_config(ROOT / "configs/local.example.json")
    model_root = ROOT / "data/models/pu_stable_v1"
    package_manifest = json.loads((model_root / "package_sha256.json").read_text())
    if {p.name for p in model_root.iterdir() if p.is_file() and not p.name.startswith(".")} != set(package_manifest) | {"package_sha256.json"}:
        raise ValueError("P/U package has missing or unhashed files")
    for filename, digest in package_manifest.items():
        if Path(filename).name != filename or hashlib.sha256((model_root / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Small P/U package manifest mismatch: " + filename)
    model_metadata = json.loads((model_root / "metadata.json").read_text())
    for filename, digest in model_metadata["resources_sha256"].items():
        if Path(filename).name != filename or hashlib.sha256((model_root / filename).read_bytes()).hexdigest() != digest:
            raise ValueError("Small P/U resource mismatch: " + filename)
    fixtures_root = ROOT / "data/pu_stable_smoke"
    fixture_reference = json.loads((fixtures_root / "reference.json").read_text())
    if (hashlib.sha256((model_root / "metadata.json").read_bytes()).hexdigest() != fixture_reference["model_metadata_sha256"] or
            len(fixture_reference["records"]) != 21 or len({r["name"] for r in fixture_reference["records"]}) != 21):
        raise ValueError("P/U fixture/model identity mismatch")
    for record in fixture_reference["records"]:
        if hashlib.sha256((fixtures_root / (record["name"] + ".cif")).read_bytes()).hexdigest() != record["cif_sha256"]:
            raise ValueError("P/U fixture source differs: " + record["name"])
    for path in (ROOT / "environments").glob("*.txt"):
        for line in path.read_text().splitlines():
            if "file:///" in line or line.startswith("-e /"):
                raise ValueError("Environment snapshot contains a machine-local install path: " + path.name)
    print(json.dumps({"status": "success", "knowledge_records": len(records), "seed_files": len(SEEDS),
                      "seed_sha256": hashes, "derived_source_rebuilds_verified": len(rebuilds), "PU_model_package_files": len(package_manifest),
                      "PU_implementation_fixtures": 21,
                      "scope": "Repository integrity and schema only; runtime and scientific accuracy require separate checks"}))


if __name__ == "__main__":
    main()
