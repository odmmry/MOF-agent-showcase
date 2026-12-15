"""Parse every pinned ARC small-set CIF and audit exact/coarse overlap, without model scores."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tarfile
import warnings

from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_arc_exposure import MANIFESTS, sha


def chemistry(composition):
    counts = {element.symbol: count for element, count in composition.element_composition.items()
              if not element.is_metal and element.symbol not in {"H", "F", "Cl", "Br", "I"}}
    return Composition(counts).reduced_formula


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["archive", "name-audit", "v4-manifest", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.archive) != "f34705f426dbfc94d3c901af6c5064b8948b08f4cf3d122b778c96c601e92cfb":
        raise ValueError("Wrong ARC v7 small-set archive")
    if sha(args.v4_manifest) != "def75407c2165fda4c93b42300faa86a4ea70a480595166ddc629f10dc78fe8f":
        raise ValueError("Wrong V4 exposure manifest")
    name_rows = json.loads((args.name_audit / "results.json").read_text())
    by_member = {row["member"]: row for row in name_rows}
    if len(by_member) != 5392 or len(by_member) != len(name_rows):
        raise ValueError("Wrong source inventory or duplicate members")
    paths = [args.archive, args.v4_manifest, args.name_audit / "results.json", args.name_audit / "protocol.json",
             Path(__file__).resolve(), Path(__file__).with_name("audit_arc_exposure.py")]
    exposures = []
    for name, expected in MANIFESTS.items():
        path = ROOT / name
        if sha(path) != expected:
            raise ValueError("Historical exposure manifest changed")
        paths.append(path)
        exposures.extend(json.loads(path.read_text())["records"])
    exposures.extend(json.loads(args.v4_manifest.read_text())["records"])
    cif_hashes = {row["cif_sha256"] for row in exposures if row.get("cif_sha256")}
    payload_hashes = {row["source_payload_sha256"] for row in exposures if row.get("source_payload_sha256")}
    coarse = {chemistry(Composition(row["composition"])) for row in exposures if row.get("composition")}
    hashes = {str(path): sha(path) for path in paths}
    args.output.mkdir(parents=True)
    (args.output / "cifs").mkdir()
    (args.output / "protocol_before_parsing.json").write_text(json.dumps({"scope": __doc__, "inputs_sha256": hashes,
        "normalization": "wrapped-sorted-p1-v1, same as prior studies; no relaxation",
        "eligibility": "Ordered, 1..2000 sites, finite positive volume, carbon and metal",
        "selection": "Every one of 5392 members; no replacement for failures; no labels, split or scores",
        "limits": "Exact hashes and nonmetal stoichiometry only; no full scaffold, topology, DOI or representation-invariant matching",
        "python": sys.version}, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    rows, seen = [], {}
    with tarfile.open(args.archive, "r:gz") as archive:
        members = [member for member in archive.getmembers() if member.isfile() and member.name.lower().endswith(".cif")]
        if len(members) != len(by_member) or {m.name for m in members} != set(by_member):
            raise ValueError("Archive members differ from exact inventory")
        for index, member in enumerate(sorted(members, key=lambda m: m.name)):
            payload = archive.extractfile(member).read()
            cid = "arc-" + hashlib.sha256(member.name.encode()).hexdigest()[:24]
            source = by_member[member.name]
            row = {"id": cid, "member": member.name, "prefix": source["prefix"], "status": "failed",
                   "source_payload_sha256": hashlib.sha256(payload).hexdigest(),
                   "prior_PU_name_or_family_hint": source["prior_PU_exposure_name_or_family_hint"],
                   "whole_QMOF_name_or_family_hint": source["whole_QMOF_name_or_family_hint"]}
            row["exact_prior_source_payload"] = row["source_payload_sha256"] in payload_hashes
            caught = []
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    structure = Structure.from_str(payload.decode(), fmt="cif")
                    if not structure.is_ordered or not 1 <= len(structure) <= 2000 or not math.isfinite(structure.volume) or structure.volume <= 0:
                        raise ValueError("Unsupported disorder, size or cell")
                    if "C" not in structure.composition or not any(e.is_metal for e in structure.composition.elements):
                        raise ValueError("Missing carbon or metal")
                    structure = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                    content = str(CifWriter(structure, symprec=None)).encode()
                digest = hashlib.sha256(content).hexdigest()
                group = chemistry(structure.composition)
                row.update(status="success", atoms=len(structure), volume=float(structure.volume),
                           composition=structure.composition.reduced_formula, chemical_group=group,
                           cif_sha256=digest, exact_prior_normalized_CIF=digest in cif_hashes,
                           coarse_chemistry_seen_before=group in coarse, exact_within_archive_predecessor=seen.get(digest))
                seen.setdefault(digest, cid)
                (args.output / "cifs" / (cid + ".cif")).write_bytes(content)
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)
            row["parse_warnings"] = [str(w.message) for w in caught]
            rows.append(row)
            if (index + 1) % 250 == 0:
                print("Parsed", index + 1, flush=True)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Candidate identifier collision")
    summary = {"scope": __doc__, "all_members": len(rows), "success": sum(row["status"] == "success" for row in rows),
               "by_prefix": {}, "no_model_scores": True, "labels_assigned": False, "split_assigned": False,
               "independent_test_established": False, "failures_retained": True}
    for prefix in sorted({row["prefix"] for row in rows}, key=lambda x: int(x[2:])):
        subset = [row for row in rows if row["prefix"] == prefix]
        summary["by_prefix"][prefix] = dict(all_members=len(subset), status=dict(Counter(row["status"] for row in subset)),
            exact_prior_normalized_CIF=sum(row.get("exact_prior_normalized_CIF", False) for row in subset),
            exact_within_archive_duplicates=sum(row.get("exact_within_archive_predecessor") is not None for row in subset),
            coarse_chemistry_seen_before=sum(row.get("coarse_chemistry_seen_before", False) for row in subset),
            success_without_name_family_or_coarse_chemistry_hint=sum(row["status"] == "success" and not row["prior_PU_name_or_family_hint"] and not row.get("coarse_chemistry_seen_before", True) for row in subset))
    if any(sha(path) != value for path, value in hashes.items()):
        raise RuntimeError("Input/source changed during audit")
    for name, value in [("records.json", rows), ("summary.json", summary)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
