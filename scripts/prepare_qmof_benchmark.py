"""Freeze a matched-DFT P/U benchmark, excluding exposed diagnostic families."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import warnings
import zipfile

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from prepare_qmof_pu import ARCHIVE_SHA256, refcode
from fetch_pu_sources import digest


SEED = "qmof-matched-pu-v2-20261110"


def linker_set(info):
    return tuple(sorted(set(info.get("mofid", {}).get("smiles_linkers") or [])))


def assign_groups(records):
    parents = {r["id"]: r["id"] for r in records}

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    seen = {}
    for r in records:
        keys = []
        if r["declared_linkers"]:
            keys.append("linker-set:" + json.dumps(r["declared_linkers"], separators=(",", ":")))
        family = refcode(r["source_id"])
        if family:
            keys.append("CSD-family:" + family)
        if r.get("cif_sha256"):
            keys.append("CIF:" + r["cif_sha256"])
        for key in keys or ["unknown:" + r["id"]]:
            if key in seen:
                a, b = find(r["id"]), find(seen[key])
                parents[max(a, b)] = min(a, b)
            else:
                seen[key] = r["id"]
    groups = {}
    for r in records:
        groups.setdefault(find(r["id"]), []).append(r["id"])
    for r in records:
        key = hashlib.sha256("\n".join(sorted(groups[find(r["id"])] )).encode()).hexdigest()
        value = int(hashlib.sha256((SEED + ":" + key).encode()).hexdigest()[:8], 16) / 2**32
        r.update(group_id=key, split="train" if value < .6 else "validation" if value < .8 else "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--exclude-diagnostic", type=Path, required=True)
    parser.add_argument("--exclude-core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=1500)
    args = parser.parse_args()
    if args.per_source < 1 or digest(args.archive, "sha256") != ARCHIVE_SHA256:
        raise ValueError("Invalid size or source checksum")
    diagnostic = json.loads(args.exclude_diagnostic.read_text())
    excluded_ids = {r["id"] for r in diagnostic["records"]}
    excluded_linkers = {tuple(r["declared_linkers"]) for r in diagnostic["records"] if r.get("declared_linkers")}
    core = json.loads(args.exclude_core.read_text())
    excluded_families = {refcode(r["source_id"]) for r in core["records"] if r["source"] == "core2019"}
    excluded_families |= {refcode(r["source_id"]) for r in diagnostic["records"]}
    excluded_families.discard(None)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cifs").mkdir()
    with zipfile.ZipFile(args.archive) as archive:
        metadata = json.loads(archive.read("qmof_database/qmof.json"))
        nested = args.output / "relaxed_structures.zip"
        nested.write_bytes(archive.read("qmof_database/relaxed_structures.zip"))
    pool = [r for r in metadata if isinstance(r["info"].get("synthesized"), bool)
            and r["qmof_id"] not in excluded_ids and linker_set(r["info"]) not in excluded_linkers
            and refcode(r["name"]) not in excluded_families]
    selected = []
    for label in [True, False]:
        candidates = [r for r in pool if r["info"]["synthesized"] is label]
        if len(candidates) < args.per_source:
            raise ValueError("Insufficient unexposed source pool")
        selected.extend(sorted(candidates, key=lambda r: hashlib.sha256((SEED + ":" + r["qmof_id"]).encode()).hexdigest())[:args.per_source])
    records = []
    with zipfile.ZipFile(nested) as archive:
        for item in selected:
            info, cid = item["info"], item["qmof_id"]
            label = int(info["synthesized"])
            r = {"id": cid, "source_id": item["name"], "source": "QMOF_P" if label else "QMOF_U",
                 "source_subtype": info.get("source"), "observed_label": label, "declared_linkers": list(linker_set(info)),
                 "declared_topology": info.get("mofid", {}).get("topology"), "doi": info.get("doi"), "status": "failed"}
            try:
                raw = archive.read("relaxed_structures/" + cid + ".cif")
                r["source_payload_sha256"] = hashlib.sha256(raw).hexdigest()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    s = Structure.from_str(raw.decode(), fmt="cif")
                r["parse_warnings"] = [str(w.message) for w in caught]
                if not s.is_ordered or not 1 <= len(s) <= 2000 or "C" not in s.composition or not any(e.is_metal for e in s.composition.elements):
                    raise ValueError("Unsupported MOF composition, disorder or size")
                s = Structure(s.lattice, s.species, s.frac_coords, to_unit_cell=True).get_sorted_structure()
                content = str(CifWriter(s, symprec=None)).encode()
                (args.output / "cifs" / (cid + ".cif")).write_bytes(content)
                r.update(status="success", cif_sha256=hashlib.sha256(content).hexdigest(), atoms=len(s),
                         composition=s.composition.reduced_formula, metals=sorted({e.symbol for e in s.composition.elements if e.is_metal}))
            except Exception as exc:
                r["error"] = type(exc).__name__ + ": " + str(exc)
            records.append(r)
    assign_groups(records)
    counts = Counter((r["split"], r["source"], r["status"]) for r in records)
    result = {"schema_version": 2, "seed": SEED, "per_source_drawn": args.per_source,
              "task": "matched-DFT reported experimental versus hypothetical MOF source (P/U), not synthesis success/failure",
              "source": "https://doi.org/10.6084/m9.figshare.13147324.v18", "license": "CC-BY-4.0",
              "attribution": "Rosen et al., Matter 2021 and npj Computational Materials 2022; QMOF",
              "source_archive_sha256": ARCHIVE_SHA256,
              "exclusions": {"diagnostic_ids": len(excluded_ids), "diagnostic_exact_linker_sets": len(excluded_linkers),
                             "exposed_CSD_families": len(excluded_families)},
              "excluded_inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.exclude_diagnostic, args.exclude_core]},
              "selection": "lowest fixed-seed hash per observed source, no replacement for preparation failures",
              "grouping": "connected components of exact annotated linker sets, CSD refcode families and identical normalized CIFs",
              "grouping_limits": "Individual scaffolds/topologies/DOIs may still overlap; missing/incorrect annotations limit family auditing",
              "split_policy": "group hash, fixed 60/20/20 before fitting; exposed V1 diagnostic IDs/linker sets/families excluded from all splits",
              "preprocessing": "both P and U use the same QMOF DFT relaxation pipeline and CIF normalization",
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "counts": [{"split": k[0], "source": k[1], "status": k[2], "n": n} for k, n in sorted(counts.items())], "records": records}
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"counts": result["counts"], "groups": len({r["group_id"] for r in records})}), flush=True)


if __name__ == "__main__":
    main()
