"""Freeze additional non-DFT P/U source identities without calculating predictions."""
import argparse
from collections import Counter
import csv
import hashlib
import heapq
import importlib.metadata
import json
import math
from pathlib import Path
import re
import warnings
import zipfile


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def normalize_doi(value):
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value or "").strip(), flags=re.I).lower()
    return value if re.fullmatch(r"10\.\d{4,9}/\S+", value) else None


def csd_family(value):
    match = re.search(r"(?:^|[-_])([A-Z]{6})(?:\d{2})?(?=[_-]|$)", str(value))
    return match[1] if match else None


def group_records(records, seed):
    """Connect all views before splitting; transitive links may create large groups."""
    parents = {row["id"]: row["id"] for row in records}
    if len(parents) != len(records):
        raise ValueError("Duplicate candidate identity")

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    seen = {}
    for row in records:
        keys = [("chemistry", row.get("chemical_group")), ("cif", row.get("cif_sha256")),
                ("family", row.get("csd_family"))]
        if row["observed_label"] == 1:
            keys.append(("publication", normalize_doi(row.get("doi"))))
        for kind, value in keys:
            if not value:
                continue
            key = (kind, value)
            if key in seen:
                a, b = find(row["id"]), find(seen[key])
                parents[max(a, b)] = min(a, b)
            else:
                seen[key] = row["id"]
    members = {}
    for row in records:
        members.setdefault(find(row["id"]), []).append(row["id"])
    group_ids = {key: sha_text("\n".join(sorted(values))) for key, values in members.items()}
    for row in records:
        identifier = group_ids[find(row["id"])]
        fraction = int(sha_text(seed + ":split:" + identifier)[:8], 16) / 2**32
        row.update(group_id=identifier, split="train" if fraction < .6 else "validation" if fraction < .8 else "test")


def main():
    import ijson
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from prepare_pu_benchmark import group_formula

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--core-archive", type=Path, required=True)
    parser.add_argument("--core-csv", type=Path, nargs=3, required=True)
    parser.add_argument("--hmof", type=Path, required=True)
    parser.add_argument("--qmof-metadata", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    inputs = [args.protocol, args.core_archive, args.hmof, args.qmof_metadata] + args.core_csv + args.exclude
    hashes = {str(path): digest(path) for path in inputs}
    core_definition = protocol["sources"]["core2024"]
    if digest(args.core_archive, "md5") != core_definition["archive_md5"]:
        raise ValueError("Wrong CoRE source archive")
    if hashes[str(args.hmof)] != protocol["sources"]["hmof"]["archive_sha256"]:
        raise ValueError("Wrong hMOF source archive")
    if hashes[str(args.qmof_metadata)] != protocol["qmof_metadata_sha256"]:
        raise ValueError("Wrong complete QMOF metadata exclusion source")
    if sorted(hashes[str(path)] for path in args.exclude) != sorted(protocol["exposed_manifests_sha256"]):
        raise ValueError("All frozen exposure manifests are required exactly once")
    metadata_paths = {}
    for path in args.core_csv:
        matched = [name for name, expected in core_definition["metadata_md5"].items()
                   if path.name.endswith(name) and digest(path, "md5") == expected]
        if len(matched) != 1 or matched[0] in metadata_paths:
            raise ValueError("CoRE metadata names/checksums do not match fixed sources")
        metadata_paths[matched[0]] = path
    if set(metadata_paths) != set(core_definition["metadata_md5"]):
        raise ValueError("Missing fixed CoRE metadata category")
    qmof = json.loads(args.qmof_metadata.read_text())
    exposed = [row for path in args.exclude for row in json.loads(path.read_text())["records"]]
    known_dois = {normalize_doi(row["info"].get("doi")) for row in qmof}
    known_dois |= {normalize_doi(row.get("doi")) for row in exposed}
    known_dois.discard(None)
    known_families = {csd_family(row["name"]) for row in qmof} | {csd_family(row["source_id"]) for row in exposed}
    known_families.discard(None)
    known_hashes = {row["cif_sha256"] for row in exposed if row.get("cif_sha256")}
    known_hmof = {row["source_id"] for row in exposed if row.get("source") == "hmof"}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "cifs").mkdir()
    (args.output / "protocol_before_preparation.json").write_bytes(protocol_bytes)
    (args.output / "inputs_before_preparation.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    helper = Path(__file__).with_name("prepare_pu_benchmark.py")
    helper_bytes = helper.read_bytes()
    (args.output / "group_formula_source.py").write_bytes(helper_bytes)
    records, excluded = [], []

    def add(row, structure_fn, payload_hash):
        row.update(status="failed", source_payload_sha256=payload_hash)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                structure = structure_fn()
                if (not structure.is_ordered or not 1 <= len(structure) <= 2000 or not math.isfinite(structure.volume) or
                        structure.volume <= 0 or "C" not in structure.composition or
                        not any(element.is_metal for element in structure.composition.elements)):
                    raise ValueError("Unsupported disorder, size, volume or MOF composition")
                structure = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                content = str(CifWriter(structure, symprec=None)).encode()
            row["parse_warnings"] = [str(item.message) for item in caught]
            cif_hash = hashlib.sha256(content).hexdigest()
            if cif_hash in known_hashes:
                excluded.append(dict(row, status="excluded", exclusion="exact exposed normalized CIF", cif_sha256=cif_hash))
                return
            (args.output / "cifs" / (row["id"] + ".cif")).write_bytes(content)
            row.update(status="success", cif_sha256=cif_hash, atoms=len(structure),
                       chemical_group=group_formula(structure), composition=structure.composition.reduced_formula,
                       metals=sorted(element.symbol for element in structure.composition.elements if element.is_metal))
        except Exception as exc:
            row["error"] = type(exc).__name__ + ": " + str(exc)
        records.append(row)

    with zipfile.ZipFile(args.core_archive) as archive:
        for name, path in sorted(metadata_paths.items()):
            category = name.split("_")[0]
            category = "Ion" if category == "ION" else category
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            for item in sorted(rows, key=lambda row: row["coreid"]):
                row = {"id": "core2024-" + sha_text(item["coreid"])[:24], "source": "core2024-si-cr",
                       "source_id": item["coreid"], "observed_label": 1, "doi": normalize_doi(item["DOI"]),
                       "source_refcode": item["refcode"], "csd_family": csd_family(item["refcode"]),
                       "category": category, "year": item["Year"], "label_semantics": "Reported source, not a new synthesis experiment"}
                reason = ("missing publication DOI" if not row["doi"] else
                          "publication in QMOF/exposed population" if row["doi"] in known_dois else
                          "known CSD family" if row["csd_family"] in known_families else None)
                if reason:
                    excluded.append(dict(row, status="excluded", exclusion=reason))
                    continue
                member = "SI/CR/" + category + "/" + item["coreid"] + ".cif"
                if member not in archive.namelist():
                    raise ValueError("Metadata member missing from recognized archive: " + member)
                payload = archive.read(member)
                row["archive_member"] = member
                add(row, lambda data=payload: Structure.from_str(data.decode(), fmt="cif"), hashlib.sha256(payload).hexdigest())
    print("CoRE prepared", len(records), "eligible identities", flush=True)
    selected, seen_ids = [], set()
    target = protocol["source_selection"]["U_drawn"]
    with zipfile.ZipFile(args.hmof) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        if len(members) != 1:
            raise ValueError("Expected exactly one hMOF JSON source")
        with archive.open(members[0]) as stream:
            for item in ijson.items(stream, "item", use_float=True):
                name = item["id"]
                if name in seen_ids:
                    raise ValueError("Duplicate hMOF source identity")
                seen_ids.add(name)
                if name in known_hmof:
                    continue
                rank = int(sha_text(protocol["seed"] + ":hmof:" + name), 16)
                entry = (-rank, name, item["atoms"])
                if len(selected) < target:
                    heapq.heappush(selected, entry)
                elif rank < -selected[0][0]:
                    heapq.heapreplace(selected, entry)
    if len(selected) != target:
        raise ValueError("Insufficient unused hypothetical source identities")
    for _, name, atoms in sorted(selected, key=lambda item: -item[0]):
        row = {"id": "hmof-" + sha_text(name)[:24], "source": "hmof", "source_id": name, "observed_label": 0,
               "doi": "10.6084/m9.figshare.15127758", "label_semantics": "Hypothetical source, not experimental failure"}
        payload = json.dumps(atoms, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        add(row, lambda a=atoms: Structure(a["lattice_mat"], a["elements"], a["coords"], coords_are_cartesian=a["cartesian"]),
            hashlib.sha256(payload).hexdigest())
    group_records(records, protocol["seed"])
    groups = Counter(row["group_id"] for row in records)
    counts = Counter((row["split"], row["source"], row["status"]) for row in records)
    for path in inputs:
        if digest(path) != hashes[str(path)]:
            raise RuntimeError("Source inputs changed during preparation")
    if Path(__file__).read_bytes() != (args.output / "source.py").read_bytes() or helper.read_bytes() != helper_bytes:
        raise RuntimeError("Preparation program changed during execution")
    manifest = {"task": protocol["scope"], "protocol_sha256": hashes[str(args.protocol)], "inputs_sha256": hashes,
                "program_sha256": digest(Path(__file__)), "normalization": protocol["normalization"],
                "helper_sha256": hashlib.sha256(helper_bytes).hexdigest(),
                "environment": {package: importlib.metadata.version(package) for package in ["pymatgen", "numpy", "ijson"]},
                "grouping": protocol["grouping"], "sources": protocol["sources"],
                "hypothetical_pool": len(seen_ids), "known_hypothetical_ids_excluded": len(known_hmof),
                "exclusions": dict(Counter(row["exclusion"] for row in excluded)),
                "groups": len(groups), "largest_group": max(groups.values()),
                "counts": [{"split": key[0], "source": key[1], "status": key[2], "n": count} for key, count in sorted(counts.items())],
                "records": sorted(records, key=lambda row: row["id"]), "excluded_records": excluded,
                "limits": protocol["limits"], "predictions": "none; split frozen before any model inference or fit"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: manifest[key] for key in ["groups", "largest_group", "counts", "exclusions"]}), flush=True)


if __name__ == "__main__":
    main()
