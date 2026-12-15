"""Freeze an attributed experimental/hypothetical MOF P/U benchmark before fitting."""
import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import tarfile
import warnings
import zipfile

import ijson
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifWriter

from fetch_pu_sources import SOURCES, digest


SEED = "mof-pu-v1-20261109"


def hash_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def group_formula(structure):
    # Coarse chemical group, not a claim to identify molecular scaffolds/topology.
    counts = {e.symbol: n for e, n in structure.composition.element_composition.items()
              if not e.is_metal and e.symbol not in {"H", "F", "Cl", "Br", "I"}}
    return Composition(counts).reduced_formula


def freeze_groups(records):
    parent = {r["id"]: r["id"] for r in records}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for record in records:
        keys = []
        if record.get("chemical_group"):
            keys.append("nonmetal-stoichiometry:" + record["chemical_group"])
        if record.get("cif_sha256"):
            keys.append("normalized-cif:" + record["cif_sha256"])
        if record["source"] == "core2019":
            match = re.match(r"^([A-Z]{6})(?:\d{2})?(?:_|$)", record["source_id"])
            if match:
                keys.append("CSD-family:" + match[1])
        keys = keys or ["unsupported-input:" + record["id"]]
        for key in keys:
            if key in seen:
                a, b = find(record["id"]), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = record["id"]
    groups = {}
    for record in records:
        groups.setdefault(find(record["id"]), []).append(record["id"])
    for record in records:
        members = sorted(groups[find(record["id"])])
        identifier = hash_text("\n".join(members))
        bucket = int(hash_text(SEED + ":split:" + identifier)[:8], 16) / 2**32
        record.update(group_id=identifier, split="train" if bucket < .6 else "validation" if bucket < .8 else "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--hmof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=1500)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("per-source must be positive")
    for source, path in [("core2019", args.core), ("hmof", args.hmof)]:
        definition = SOURCES[source]
        if digest(path, definition["algorithm"]) != definition["checksum"]:
            raise ValueError("Source archive checksum mismatch: " + source)
    args.output.mkdir(parents=True, exist_ok=False)
    cifs = args.output / "cifs"
    cifs.mkdir()
    records = []

    def add(source, source_id, structure_fn, source_sha256):
        cid = hash_text(source + ":" + source_id)[:24]
        record = {"id": cid, "source": source, "source_id": source_id, "observed_label": 1 if source == "core2019" else 0,
                  "label_semantics": "P: reported experimental" if source == "core2019" else "U: hypothetical, not a failed experiment",
                  "source_payload_sha256": source_sha256, "status": "failed"}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                s = structure_fn()
            record["parse_warnings"] = [str(w.message) for w in caught]
            if not s.is_ordered or not 1 <= len(s) <= 2000 or not math.isfinite(s.volume) or s.volume <= 0:
                raise ValueError("Unsupported disorder, size (1..2000 sites), or cell volume")
            if "C" not in s.composition or not any(e.is_metal for e in s.composition.elements):
                raise ValueError("Candidate lacks carbon or metal")
            # Apply the same writer and wrapped coordinates to both sources.
            s = Structure(s.lattice, s.species, s.frac_coords, to_unit_cell=True).get_sorted_structure()
            content = str(CifWriter(s, symprec=None)).encode()
            (cifs / (cid + ".cif")).write_bytes(content)
            record.update(status="success", cif_sha256=hashlib.sha256(content).hexdigest(), atoms=len(s),
                          chemical_group=group_formula(s), composition=s.composition.reduced_formula,
                          metals=sorted({e.symbol for e in s.composition.elements if e.is_metal}),
                          atom_density=len(s) / s.volume, mass_density=float(s.density))
        except Exception as exc:
            record["error"] = type(exc).__name__ + ": " + str(exc)
        records.append(record)

    with tarfile.open(args.core) as archive:
        pool = [m for m in archive.getmembers() if m.isfile() and m.name.startswith("structure_10143/") and m.name.endswith(".cif")]
        if len(pool) < args.per_source:
            raise ValueError("Not enough ordered CoRE members")
        chosen = sorted(pool, key=lambda m: hash_text(SEED + ":core:" + m.name))[:args.per_source]
        for member in chosen:
            raw = archive.extractfile(member).read()
            add("core2019", Path(member.name).stem, lambda raw=raw: Structure.from_str(raw.decode(), fmt="cif"), hashlib.sha256(raw).hexdigest())
        print("CoRE selected/processed", len(chosen), flush=True)
    selected, ids = [], set()
    with zipfile.ZipFile(args.hmof) as archive, archive.open(archive.namelist()[0]) as stream:
        for item in ijson.items(stream, "item", use_float=True):
            name = item["id"]
            if name in ids:
                raise ValueError("Duplicate hypothetical source ID")
            ids.add(name)
            rank = int(hash_text(SEED + ":hmof:" + name), 16)
            entry = (-rank, name, item["atoms"])
            if len(selected) < args.per_source:
                heapq.heappush(selected, entry)
            elif rank < -selected[0][0]:
                heapq.heapreplace(selected, entry)
    if len(selected) != args.per_source:
        raise ValueError("Not enough hypothetical records")
    for _, name, atoms in sorted(selected, key=lambda x: -x[0]):
        raw = json.dumps(atoms, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        add("hmof", name, lambda a=atoms: Structure(a["lattice_mat"], a["elements"], a["coords"], coords_are_cartesian=a["cartesian"]), hashlib.sha256(raw).hexdigest())
    freeze_groups(records)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Candidate identifier collision")
    counts = Counter((r["split"], r["source"], r["status"]) for r in records)
    manifest = {"schema_version": 1, "seed": SEED, "per_source_drawn": args.per_source,
                "source_counts": {"core2019_ordered_pool": len(pool), "hypothetical_pool": len(ids)},
                "task": "MOF positive/unlabeled source discrimination; U is not experimental failure",
                "selection": "lowest SHA256(seed:source:source_id); no replacement after parse failure",
                "normalization": "same pymatgen CIF writer, wrapped fractional coordinates, sorted sites; no geometry optimization",
                "grouping": "connected components of nonmetal stoichiometry (excluding H/halogens), recognized CSD six-letter family, and identical normalized CIF",
                "grouping_limits": "Coarse chemistry groups do not prove topology/linker/DOI independence; unknown original checkpoint training overlap",
                "split_policy": "SHA256 group hash; 60% train / 20% validation / 20% test; seed fixed before fitting",
                "sources": {k: dict(v, archive_sha256=digest(args.core if k == "core2019" else args.hmof, "sha256")) for k, v in SOURCES.items()},
                "counts": [{"split": k[0], "source": k[1], "status": k[2], "n": v} for k, v in sorted(counts.items())],
                "records": sorted(records, key=lambda r: r["id"])}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"counts": manifest["counts"], "groups": len({r["group_id"] for r in records})}), flush=True)


if __name__ == "__main__":
    main()
