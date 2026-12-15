"""Freeze public unrelaxed counterparts of the already observed V2 test, without fitting."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import warnings
import zipfile

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=["train", "validation", "test"], default=["test"])
    args = parser.parse_args()
    manifest_path = args.data / "manifest.json"
    original = json.loads(manifest_path.read_text())
    frozen = json.loads((args.benchmark / "frozen_protocol.json").read_text())
    if sha(manifest_path) != frozen["manifest_sha256"] or sha(args.archive) != original["source_archive_sha256"]:
        raise ValueError("Source differs from frozen experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cifs").mkdir()
    with zipfile.ZipFile(args.archive) as archive:
        with zipfile.ZipFile(io.BytesIO(archive.read("qmof_database/unrelaxed_structures.zip"))) as raw:
            names = {}
            for member in raw.namelist():
                if member.endswith(".cif"):
                    stem = Path(member).stem
                    if stem in names:
                        raise ValueError("Ambiguous unrelaxed source name")
                    names[stem] = member
            records = []
            for source in original["records"]:
                if source["split"] not in args.splits:
                    continue
                record = dict(source, relaxed_cif_sha256=source.get("cif_sha256"), status="failed")
                record.pop("cif_sha256", None)
                member = names.get(source["source_id"])
                try:
                    if member is None:
                        raise FileNotFoundError("No public raw CIF counterpart; no CSD access or surrogate replacement")
                    payload = raw.read(member)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        structure = Structure.from_str(payload.decode(), fmt="cif")
                        if not structure.is_ordered:
                            raise ValueError("Unordered raw structure")
                        structure = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True)
                        structure = structure.get_sorted_structure()
                        destination = args.output / "cifs" / (source["id"] + ".cif")
                        CifWriter(structure, symprec=None).write_file(destination)
                    record.update(status="success", cif_sha256=sha(destination), archive_member=member,
                                  source_payload_sha256=hashlib.sha256(payload).hexdigest(),
                                  atoms=len(structure), composition=structure.composition.reduced_formula,
                                  parse_warnings=[str(w.message) for w in caught])
                    # A paired comparison requires identical chemistry, not just a shared name.
                    relaxed = Structure.from_file(args.data / "cifs" / (source["id"] + ".cif"))
                    if structure.composition != relaxed.composition:
                        raise ValueError("Raw/relaxed atom composition differs; not an exact geometry pair")
                except Exception as exc:
                    record.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
                records.append(record)
    counts = Counter((r["observed_label"], r["status"]) for r in records)
    result = dict(original, task="Paired public raw/DFT geometries on fixed V2 splits; not a new blind holdout",
                  records=records, counts=[{"label": k[0], "status": k[1], "n": v} for k, v in sorted(counts.items())],
                  parent_manifest_sha256=sha(manifest_path),
                  parent_selection_sha256=sha(args.benchmark / "validation_selection.json"),
                  preprocessing="Public original CIF, wrapped coordinates, sorted sites, same writer; no optimization",
                  protocol={"fitting": "none during preparation", "splits": args.splits,
                            "selection": "every ID in requested V2 splits, no replacement; public exact-name and composition pairs only",
                            "thresholds": "original V2 validation thresholds; no changes",
                            "missing": "retain all 597 IDs; unavailable raw CIFs and preparation failures explicit",
                            "interpretation": "Availability-skewed paired diagnostic; P/U still not experimental failure labels"},
                  program_sha256=sha(Path(__file__)))
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
