"""Audit ARC names against prior P/U exposure and QMOF metadata; never assign labels."""
import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {
    "reports/2026-11-09/mof-pu-benchmark/frozen_manifest.json": "d3eeadff178e8a25eeafd1b94bde9a5e479bd1118f9f9740291be8e6e038b51c",
    "reports/2026-11-10/mof-pu-diagnostics/external_manifest.json": "1da79c801c75bbdf2247284c65385b7b89087b439e3292f2ad3a126e742fe13b",
    "reports/2026-11-10/mof-pu-matched-v2/frozen_manifest.json": "48f2c6c888401365183c923e8134a1c8bdf347a6fd86ff3a7cf59e20e7cf4051",
    "reports/2026-11-11/pu-raw-domain-v3/manifest_before_fit.json": "5ffbe24787e6fed561189a56f62133cdc10c875a4c5d95f7955cfbca66cde808",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family(name):
    # Restricted to a standalone six-letter CSD-like token with optional suffix.
    # It is an overlap clue, not proof that a token is a valid CSD accession.
    match = re.search(r"(?:^|[-_])([A-Z]{6})(?:\d{2})?(?=[_-]|$)", str(name).upper())
    return match[1] if match else None


def name_key(name):
    value = Path(str(name)).stem.lower()
    value = re.sub(r"^db\d+-", "", value)
    value = re.sub(r"_repeat$", "", value)
    # These are only name similarity hints: archives can rename structures and
    # preserve or alter the geometry. Matching is deliberately not called ID equality.
    value = re.sub(r"^(?:boydwoo_str_|gmof_|core_)", "", value)
    return value.replace(".sym.", "_sym_")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--qmof-metadata", type=Path, required=True)
    parser.add_argument("--v4-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.qmof_metadata) != "fc9facd7d0f5790d9df6418d283df8c07d2a5a0525b712426b644c6fb548b56b":
        raise ValueError("Wrong fixed QMOF metadata view")
    if sha(args.v4_manifest) != "def75407c2165fda4c93b42300faa86a4ea70a480595166ddc629f10dc78fe8f":
        raise ValueError("Wrong V4 exposure manifest")
    inventory = json.loads(args.inventory.read_text())
    if inventory["cif_members"] != 5392 or inventory["scores_computed"]:
        raise ValueError("This audit expects the fixed unscored source inventory")
    manifests = []
    paths = [args.inventory, args.qmof_metadata, args.v4_manifest, Path(__file__).resolve()]
    for name, expected in MANIFESTS.items():
        path = ROOT / name
        if expected is not None and sha(path) != expected:
            raise ValueError("Historical exposure manifest changed")
        paths.append(path)
        manifests.append(json.loads(path.read_text()))
    manifests.append(json.loads(args.v4_manifest.read_text()))
    hashes = {str(path): sha(path) for path in paths}
    args.output.mkdir(parents=True)
    (args.output / "protocol.json").write_text(json.dumps({"scope": __doc__, "inputs_sha256": hashes,
        "no_scores_or_splits": True, "coverage": "Five existing P/U exposure manifests plus whole QMOF v18 metadata",
        "limits": "Name/family overlap clues only; no DOI recovery, geometry matching or pretraining decontamination"}, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    exposed = [row for manifest in manifests for row in manifest["records"]]
    seen_names, seen_families = {}, {}
    for row in exposed:
        for field in ["source_id", "source_refcode"]:
            if row.get(field):
                seen_names.setdefault(name_key(row[field]), set()).add(row["id"])
                token = family(row[field])
                if token:
                    seen_families.setdefault(token, set()).add(row["id"])
        if row.get("csd_family"):
            seen_families.setdefault(row["csd_family"].upper(), set()).add(row["id"])
    qmof = json.loads(args.qmof_metadata.read_text())
    qmof_names = {name_key(row["name"]) for row in qmof}
    qmof_families = {family(row["name"]) for row in qmof} - {None}
    rows = []
    for name in inventory["member_paths"]:
        prefix = re.match(r"(DB\d+)-", Path(name).name)
        if not prefix:
            raise ValueError("Unexpected unclassified archive member name")
        token = family(re.sub(r"^DB\d+-", "", Path(name).stem)) if prefix[1] in {"DB12", "DB14"} else None
        key = name_key(name)
        matches = sorted(seen_names.get(key, set()) | seen_families.get(token, set()))
        rows.append({"member": name, "prefix": prefix[1], "name_hint": key,
            "reported_source_family_hint": token, "prior_PU_exposure_name_or_family_hint": bool(matches),
            "matching_prior_ids": matches, "whole_QMOF_name_or_family_hint": key in qmof_names or token in qmof_families})
    summary = {"scope": __doc__, "rows": len(rows), "by_prefix": {}, "scores_computed": False,
        "labels_assigned": False, "independence_verified": False,
        "unmatched_semantics": "Absence of these name/family hints does not prove novel identity, geometry, ligand, DOI or provider",
        "all_PU_exposure_records_before_deduplication": len(exposed)}
    for prefix in sorted({row["prefix"] for row in rows}, key=lambda x: int(x[2:])):
        subset = [row for row in rows if row["prefix"] == prefix]
        summary["by_prefix"][prefix] = {"all": len(subset), "prior_PU_name_or_family_hints": sum(row["prior_PU_exposure_name_or_family_hint"] for row in subset),
            "whole_QMOF_name_or_family_hints": sum(row["whole_QMOF_name_or_family_hint"] for row in subset)}
    if any(sha(path) != value for path, value in hashes.items()):
        raise RuntimeError("Audit input/source changed")
    for name, value in [("summary.json", summary), ("results.json", rows)]:
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
