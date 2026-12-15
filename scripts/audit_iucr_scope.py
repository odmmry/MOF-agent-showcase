"""Check IUCr crystal inputs and framework scope within the fixed missing QMOF cohort."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from scripts.audit_cod_candidate_source import check_originals
from scripts.audit_qmof_cod_recovery import RELAXED_ARCHIVE_MD5, SIZE_LIMIT, open_structure
from scripts.prepare_pu_raw_multisource import digest


COD_SNAPSHOT_REVISION = "7d0b1c92860e8092ac469c6d3780f9666c305692"
HB5748_WATER_LABELS = {"O14", "O15", "H14A", "H14B", "H15A", "H15B"}


def make_plan(parent):
    raw = gzip.decompress(parent.read_bytes())
    rows = [row for row in json.loads(raw)["targets"]
            if not row["variants"] and (row.get("doi") or "").startswith("10.1107/")]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate target identity")
    return {
        "source_sha256": sha256(raw).hexdigest(),
        "rule": "Every absent DREAMS-COD target with IUCr prefix 10.1107, before inspecting answers",
        "rows": rows,
    }


def compare_hb5748_without_lattice_water(structure, reference, matcher):
    """Compare only the guest-water removal described by the HB5748 publication."""
    candidate = structure.copy()
    removed = {i: site.label for i, site in enumerate(candidate) if site.label in HB5748_WATER_LABELS}
    label_counts = Counter(removed.values())
    if label_counts != {label: 4 for label in HB5748_WATER_LABELS}:
        raise ValueError("Unexpected lattice-water labels in COD 2228725")
    candidate.remove_sites(list(removed))
    same_composition = candidate.composition.reduced_formula == reference.composition.reduced_formula
    return {
        "publication": "https://journals.iucr.org/e/issues/2011/01/00/hb5748/",
        "removed_labels": dict(sorted(label_counts.items())),
        "remaining_sites": len(candidate),
        "same_full_composition": same_composition,
        "same_composition_geometry_match": bool(same_composition and matcher.fit(candidate, reference, symmetric=True)),
    }


def inspect_geometry(plan, archive_path, originals=None, snapshots=None):
    from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
    from scripts.audit_framework_connectivity import audit_cif
    from scripts.audit_reported_input_recovery import MATCHER

    if digest(archive_path, "md5") != RELAXED_ARCHIVE_MD5:
        raise ValueError("QMOF geometry archive differs from the frozen release")
    records = defaultdict(list)
    if snapshots is not None:
        identities = set()
        for line in snapshots.read_text().splitlines():
            receipt = json.loads(line)
            if receipt["status"] == "complete" and receipt["snapshot_sha256"] != COD_SNAPSHOT_REVISION:
                raise ValueError("COD receipt differs from the frozen snapshot version")
            for row in receipt.get("rows", []):
                if row["cod_id"] in identities:
                    raise ValueError("Duplicate COD accession in snapshot receipts")
                identities.add(row["cod_id"])
                records[row["doi"]].append(row)

    matcher = StructureMatcher(**MATCHER, comparator=ElementComparator())
    rows = []
    with zipfile.ZipFile(archive_path) as archive, TemporaryDirectory() as work:
        member_counts = Counter(archive.namelist())
        for target in plan["rows"]:
            row = {k: target[k] for k in ("id", "doi", "source_id", "group_id", "relaxed_member")}
            rows.append(row)
            member = archive.getinfo(target["relaxed_member"])
            if member_counts[member.filename] != 1 or member.file_size > SIZE_LIMIT:
                raise ValueError("Ambiguous or oversized DFT comparison input")
            payload = archive.read(member)
            path = Path(work) / (target["id"] + ".cif")
            path.write_bytes(payload)
            row["DFT_geometry_sha256"] = sha256(payload).hexdigest()
            row["DFT_connectivity"] = audit_cif(path)
            row["originals"] = []
            reference = open_structure(payload)
            row["DFT_composition"] = reference.composition.reduced_formula
            for receipt in sorted(records[target["doi"]], key=lambda entry: entry["cod_id"]):
                sample = dict(cod_id=receipt["cod_id"], doi=target["doi"])
                checked, = check_originals([sample], originals, include_publication=True)
                row["originals"].append(checked)
                if receipt["status"] != "downloaded":
                    continue
                original = originals / (sample["cod_id"] + ".cif")
                if checked.get("sha256") != receipt["sha256"]:
                    raise ValueError("COD original differs from the download receipt")
                if checked["status"] != "read" or not checked["doi_matches"] or not checked["basic_eligible"]:
                    continue
                original_bytes = original.read_bytes()
                if sha256(original_bytes).hexdigest() != receipt["sha256"]:
                    raise ValueError("COD original changed during the audit")
                checked["original_connectivity"] = audit_cif(original)
                try:
                    structure = open_structure(original_bytes)
                    formula = structure.composition.reduced_formula
                    same_composition = formula == row["DFT_composition"]
                    checked.update(
                        original_composition=formula,
                        same_full_composition=same_composition,
                        same_composition_geometry_match=bool(
                            same_composition and matcher.fit(structure, reference, symmetric=True)
                        ),
                    )
                    if target["source_id"] == "FOHSAW01_FSR" and sample["cod_id"] == "2228725":
                        checked["water_removal_comparison"] = compare_hb5748_without_lattice_water(
                            structure, reference, matcher
                        )
                except (ValueError, OSError, AssertionError, TypeError, IndexError, KeyError) as exc:
                    checked["comparison_error"] = f"{type(exc).__name__}: {exc}"
    return {
        "plan": plan,
        "rows": rows,
        "pymatgen_version": version("pymatgen"),
        "scores_computed": False,
        "labels_changed": False,
        "geometry_scope": (
            "DFT comparisons and heuristic periodic connectivity; framework identity and voids require publication review"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True, help="Prior fixed QMOF COD recovery plan archive")
    parser.add_argument("--relaxed", type=Path)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--snapshot-receipts", type=Path)
    args = parser.parse_args()
    if (args.originals is None) != (args.snapshot_receipts is None):
        parser.error("--originals and --snapshot-receipts must be supplied together")
    if args.originals is not None and args.relaxed is None:
        parser.error("--relaxed is required for an original-versus-DFT comparison")
    plan = make_plan(args.parent)
    data = plan if args.relaxed is None else inspect_geometry(plan, args.relaxed, args.originals, args.snapshot_receipts)
    print(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
