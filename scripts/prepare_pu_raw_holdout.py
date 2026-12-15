"""Freeze never-scored public raw structures before raw-domain calibration."""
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

from prepare_qmof_pu import ARCHIVE_SHA256, refcode
from prepare_qmof_benchmark import assign_groups, linker_set


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha(args.archive) != ARCHIVE_SHA256:
        raise ValueError("Unrecognized source")
    protocol = json.loads(args.protocol.read_text())
    seen = []
    for path in args.exclude:
        seen.extend(json.loads(path.read_text())["records"])
    ids = {r["id"] for r in seen}
    families = {refcode(r["source_id"]) for r in seen} - {None}
    linkers = {tuple(sorted(r["declared_linkers"])) for r in seen if r.get("declared_linkers")}
    dois = {r["doi"] for r in seen if r.get("doi")}
    hashes = {r["cif_sha256"] for r in seen if r.get("cif_sha256")}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cifs").mkdir()
    records = []
    with zipfile.ZipFile(args.archive) as archive:
        metadata = json.loads(archive.read("qmof_database/qmof.json"))
        with zipfile.ZipFile(io.BytesIO(archive.read("qmof_database/unrelaxed_structures.zip"))) as raw:
            names = {}
            for member in raw.namelist():
                if member.endswith(".cif"):
                    key = Path(member).stem
                    if key in names:
                        raise ValueError("Duplicate raw source name")
                    names[key] = member
            selected = [r for r in metadata if r["name"] in names and isinstance(r["info"].get("synthesized"), bool)
                        and r["qmof_id"] not in ids and refcode(r["name"]) not in families
                        and linker_set(r["info"]) not in linkers]
            # No score or model output is used to choose this population.
            for item in sorted(selected, key=lambda r: r["qmof_id"]):
                info, cid = item["info"], item["qmof_id"]
                label = int(info["synthesized"])
                record = {"id": cid, "source_id": item["name"], "source": "QMOF_P" if label else "QMOF_U",
                          "source_subtype": info.get("source"), "observed_label": label, "declared_linkers": list(linker_set(info)),
                          "declared_topology": info.get("mofid", {}).get("topology"), "doi": info.get("doi"),
                          "known_DOI_shared_with_development": bool(info.get("doi") and info["doi"] in dois), "status": "failed"}
                try:
                    member = names[item["name"]]
                    payload = raw.read(member)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        structure = Structure.from_str(payload.decode(), fmt="cif")
                        if not structure.is_ordered or not 1 <= len(structure) <= 2000 or "C" not in structure.composition or not any(e.is_metal for e in structure.composition.elements):
                            raise ValueError("Unsupported MOF composition, disorder or size")
                        structure = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                        content = str(CifWriter(structure, symprec=None)).encode()
                    digest = hashlib.sha256(content).hexdigest()
                    if digest in hashes:
                        raise ValueError("Exact normalized development CIF overlap")
                    (args.output / "cifs" / (cid + ".cif")).write_bytes(content)
                    record.update(status="success", cif_sha256=digest, source_payload_sha256=hashlib.sha256(payload).hexdigest(),
                                  archive_member=member, atoms=len(structure), composition=structure.composition.reduced_formula,
                                  metals=sorted(e.symbol for e in structure.composition.elements if e.is_metal),
                                  parse_warnings=[str(w.message) for w in caught])
                except Exception as exc:
                    record["error"] = type(exc).__name__ + ": " + str(exc)
                records.append(record)
    assign_groups(records)
    for r in records:
        r["split"] = "test"
    counts = Counter((r["observed_label"], r["status"]) for r in records)
    manifest = {"task": protocol["scope"], "protocol": protocol, "protocol_sha256": sha(args.protocol),
                "source": "https://doi.org/10.6084/m9.figshare.13147324.v18", "license": "CC-BY-4.0",
                "attribution": "Rosen et al., Matter 2021 and npj Computational Materials 2022; QMOF",
                "source_archive_sha256": ARCHIVE_SHA256, "program_sha256": sha(Path(__file__)),
                "excluded_manifests_sha256": {str(p): sha(p) for p in args.exclude},
                "exclusions": {"IDs": len(ids), "CSD_families": len(families), "exact_linker_sets": len(linkers)},
                "shared_DOI_records": sum(r["known_DOI_shared_with_development"] for r in records),
                "selection": "All public available unseen identities meeting metadata exclusions; no replacement for structural failures",
                "preprocessing": "original public pre-DFT CIF, wrap/sort/same writer; no optimization",
                "counts": [{"label": k[0], "status": k[1], "n": n} for k, n in sorted(counts.items())], "records": records}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
