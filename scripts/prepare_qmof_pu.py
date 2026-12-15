"""Prepare a fixed QMOF external P/U challenge with common DFT preprocessing."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import warnings
import zipfile

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from prepare_pu_benchmark import group_formula
from fetch_pu_sources import digest


ARCHIVE_SHA256 = "97d23c0b4f9e5a30888e53dc16222b90443ad7167c3284d2258615d9f44eceef"
SEED = "qmof-external-pu-v1-20261110"


def refcode(name):
    match = re.search(r"(?:^|[-_])([A-Z]{6})(?:\d{2})?(?=[_-]|$)", name)
    return match[1] if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=250)
    args = parser.parse_args()
    if args.per_source < 1 or digest(args.archive, "sha256") != ARCHIVE_SHA256:
        raise ValueError("Invalid sample size or unrecognized QMOF archive")
    exclude = json.loads(args.exclude_manifest.read_text())
    excluded_refcodes = {refcode(r["source_id"]) for r in exclude["records"] if r["source"] == "core2019"}
    excluded_refcodes.discard(None)
    args.output.mkdir(parents=True, exist_ok=False)
    cifs = args.output / "cifs"
    cifs.mkdir()
    with zipfile.ZipFile(args.archive) as archive:
        metadata = json.loads(archive.read("qmof_database/qmof.json"))
        nested = args.output / "relaxed_structures.zip"
        nested.write_bytes(archive.read("qmof_database/relaxed_structures.zip"))
    available = [r for r in metadata if isinstance(r["info"].get("synthesized"), bool)
                 and refcode(r["name"]) not in excluded_refcodes]
    chosen = []
    for label in [True, False]:
        pool = [r for r in available if r["info"]["synthesized"] is label]
        ranked = sorted(pool, key=lambda r: hashlib.sha256((SEED + ":" + r["qmof_id"]).encode()).hexdigest())
        if len(ranked) < args.per_source:
            raise ValueError("Not enough QMOF records")
        chosen.extend(ranked[:args.per_source])
    records = []
    with zipfile.ZipFile(nested) as structures:
        for item in chosen:
            cid = item["qmof_id"]
            info = item["info"]
            label = int(info["synthesized"])
            linkers = sorted(set(info.get("mofid", {}).get("smiles_linkers") or []))
            row = {"id": cid, "source_id": item["name"], "source": "QMOF_" + ("P" if label else "U"),
                   "source_subtype": info.get("source"), "observed_label": label, "split": "test",
                   "doi": info.get("doi"), "declared_linkers": linkers,
                   "declared_topology": info.get("mofid", {}).get("topology"),
                   "group_id": hashlib.sha256(("linkers:" + ".".join(linkers) if linkers else cid).encode()).hexdigest(),
                   "status": "failed"}
            try:
                raw = structures.read("relaxed_structures/" + cid + ".cif")
                row["source_payload_sha256"] = hashlib.sha256(raw).hexdigest()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    s = Structure.from_str(raw.decode(), fmt="cif")
                row["parse_warnings"] = [str(w.message) for w in caught]
                if not s.is_ordered or not 1 <= len(s) <= 2000 or "C" not in s.composition or not any(e.is_metal for e in s.composition.elements):
                    raise ValueError("Input outside ordered MOF interface")
                s = Structure(s.lattice, s.species, s.frac_coords, to_unit_cell=True).get_sorted_structure()
                content = str(CifWriter(s, symprec=None)).encode()
                (cifs / (cid + ".cif")).write_bytes(content)
                row.update(status="success", cif_sha256=hashlib.sha256(content).hexdigest(), atoms=len(s),
                           chemical_group=group_formula(s), composition=s.composition.reduced_formula,
                           metals=sorted({e.symbol for e in s.composition.elements if e.is_metal}))
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)
            records.append(row)
    manifest = {"task": "external reported/hypothetical source challenge; U is not failed synthesis",
                "seed": SEED, "source_archive_sha256": ARCHIVE_SHA256,
                "source": "https://doi.org/10.6084/m9.figshare.13147324.v18", "license": "CC-BY-4.0",
                "attribution": "Rosen et al., Matter 2021 and npj Computational Materials 2022; QMOF v18",
                "per_source_drawn": args.per_source, "excluded_known_refcodes": len(excluded_refcodes),
                "exclude_manifest_sha256": hashlib.sha256(args.exclude_manifest.read_bytes()).hexdigest(),
                "selection": "lowest fixed-seed SHA256(qmof_id) per observed source; no replacement after failure",
                "preprocessing": "all input structures share QMOF DFT relaxation; same final CIF writer for P and U",
                "interpretation": "out-of-source diagnostic on the already selected v1 model, no tuning; linker/topology overlap not excluded",
                "records": records}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"drawn": len(records), "prepared": sum(r["status"] == "success" for r in records)}), flush=True)


if __name__ == "__main__":
    main()
