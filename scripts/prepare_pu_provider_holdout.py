"""Prepare fixed V5 raw development and entire-provider ARC holdout, without scores."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_arc_exposure import MANIFESTS, family
from scripts.fetch_pu_sources import digest
from scripts.prepare_pu_raw_multisource import group_records


def checked_parent_cifs(historical, qmof_ids, v4_ids, v1_data, v4_data):
    paths = []
    for row in historical.values():
        if row["id"] in qmof_ids or row["status"] != "success":
            continue
        parent = v4_data if row["id"] in v4_ids else v1_data
        path = parent / "cifs" / (row["id"] + ".cif")
        if not path.exists():
            raise FileNotFoundError("Restore the frozen public parent CIF before preparation: " + str(path))
        if digest(path, "sha256") != row["cif_sha256"]:
            raise ValueError("Frozen parent CIF changed: " + str(path))
        paths.append(path)
    return paths


def partition_components(records, seed):
    """Remove whole development components touching any held-out identity."""
    group_records(records, seed)
    forbidden = {r["group_id"] for r in records if r["partition_role"] == "holdout"}
    for row in records:
        if row["partition_role"] == "holdout":
            row["split"] = "test"
        elif row["group_id"] in forbidden:
            row.update(split="excluded", partition_role="excluded-development",
                       exclusion_reason="Entire connected component touches fixed holdout")
        else:
            fraction = int(hashlib.sha256((seed + ":split:" + row["group_id"]).encode()).hexdigest()[:8], 16) / 2**32
            row["split"] = "train" if fraction < .8 else "validation"
    return records


def main():
    from pymatgen.core import Composition, Structure
    from pymatgen.io.cif import CifWriter
    import importlib.metadata

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["protocol", "qmof", "qmof-metadata", "v1-data", "v4-data", "arc-archive", "arc-data", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = json.loads(args.protocol.read_text())
    expected = protocol["development"]
    if digest(args.qmof, "sha256") != expected["QMOF_archive_sha256"] or digest(args.arc_archive, "sha256") != protocol["arc"]["archive_sha256"]:
        raise ValueError("Wrong original archive")
    if digest(args.qmof_metadata, "sha256") != "fc9facd7d0f5790d9df6418d283df8c07d2a5a0525b712426b644c6fb548b56b":
        raise ValueError("Wrong QMOF metadata")
    if digest(args.arc_data / "records.json", "sha256") != protocol["arc"]["structure_audit_records_sha256"]:
        raise ValueError("ARC structure inventory changed")
    source_paths = [ROOT / path for path in MANIFESTS] + [args.v4_data / "manifest.json"]
    if sorted(digest(path, "sha256") for path in source_paths) != sorted(expected["historical_manifests_sha256"]):
        raise ValueError("All five exact historical manifests are required")
    if digest(args.v1_data / "manifest.json", "sha256") != MANIFESTS["reports/2026-11-09/mof-pu-benchmark/frozen_manifest.json"]:
        raise ValueError("V1 original inputs changed")
    dependency_paths = [Path(__file__).resolve(), ROOT / "scripts/prepare_pu_raw_multisource.py",
                        ROOT / "scripts/audit_arc_exposure.py", ROOT / "scripts/fetch_pu_sources.py"]
    inputs = [args.protocol, args.qmof, args.qmof_metadata, args.arc_archive, args.arc_data / "records.json", args.v1_data / "manifest.json"] + source_paths + dependency_paths
    hashes = {str(path): digest(path, "sha256") for path in inputs}
    args.output.mkdir(parents=True)
    for name in ["source", "prepared-development-cifs", "development/cifs", "holdout/cifs"]:
        (args.output / name).mkdir(parents=True)
    for path in dependency_paths:
        shutil.copy2(path, args.output / "source" / path.name)
    (args.output / "protocol_before_preparation.json").write_text(json.dumps({"inputs_sha256": hashes, "protocol": protocol,
        "no_scores": True, "packages": {name: importlib.metadata.version(name) for name in ["pymatgen", "numpy", "monty"]}}, indent=2) + "\n")
    historical = {}
    v4_ids = set()
    for path in source_paths:
        for record in json.loads(path.read_text())["records"]:
            if record["id"] in historical:
                if historical[record["id"]]["observed_label"] != record["observed_label"]:
                    raise ValueError("Conflicting historical source labels")
                raise ValueError("Unexpected duplicate historical identity; no silent precedence")
            historical[record["id"]] = record
            if path == args.v4_data / "manifest.json":
                v4_ids.add(record["id"])
    qmof = {row["qmof_id"]: row for row in json.loads(args.qmof_metadata.read_text())}
    parent_paths = checked_parent_cifs(historical, set(qmof), v4_ids, args.v1_data, args.v4_data)
    # Bind every already-prepared public source CIF as well as its manifest;
    # corruption/missing recovery must not silently change this population.
    hashes.update({str(path): digest(path, "sha256") for path in parent_paths})
    (args.output / "parent_CIF_integrity_before_parsing.json").write_text(json.dumps({str(path): hashes[str(path)] for path in parent_paths}, indent=2) + "\n")
    rows = []
    with zipfile.ZipFile(args.qmof) as outer:
        raw_bytes = outer.read("qmof_database/unrelaxed_structures.zip")
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as raw:
        names = {}
        for member in raw.namelist():
            if member.endswith(".cif"):
                key = Path(member).stem
                if key in names:
                    raise ValueError("Duplicate public raw source name")
                names[key] = member
        for index, old in enumerate(sorted(historical.values(), key=lambda row: row["id"])):
            row = {key: old.get(key) for key in ["id", "source_id", "observed_label", "doi"]}
            row.update(partition_role="development", status="failed", source_provider=old.get("source_subtype") or old["source"],
                       csd_family=old.get("csd_family") or family(old.get("source_refcode") or old["source_id"]),
                       historical_status=old["status"])
            caught = []
            try:
                if row["id"] in qmof:
                    info = qmof[row["id"]]
                    if not isinstance(info["info"].get("synthesized"), bool) or int(info["info"]["synthesized"]) != row["observed_label"]:
                        raise ValueError("QMOF source label disagreement")
                    if info["name"] not in names:
                        raise FileNotFoundError("Original public pre-DFT CIF unavailable; no DFT substitution")
                    payload = raw.read(names[info["name"]])
                    row.update(source_provider=info["info"]["source"], original_member=names[info["name"]])
                else:
                    parent = args.v4_data if old["id"] in v4_ids else args.v1_data
                    path = parent / "cifs" / (old["id"] + ".cif")
                    if not path.exists() or digest(path, "sha256") != old.get("cif_sha256"):
                        raise FileNotFoundError("Original normalized raw input unavailable or hash mismatch")
                    payload = path.read_bytes()
                    row.update(parent_CIF=str(path), predecessor_cif_sha256=old["cif_sha256"])
                row["input_payload_sha256"] = hashlib.sha256(payload).hexdigest()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    structure = Structure.from_str(payload.decode(), fmt="cif")
                    if not structure.is_ordered or not 1 <= len(structure) <= 2000 or not math.isfinite(structure.volume) or structure.volume <= 0:
                        raise ValueError("Unsupported disorder, size or cell")
                    if "C" not in structure.composition or not any(e.is_metal for e in structure.composition.elements):
                        raise ValueError("Missing carbon or metal")
                    structure = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                    content = str(CifWriter(structure, symprec=None)).encode()
                counts = {e.symbol: n for e, n in structure.composition.element_composition.items() if not e.is_metal and e.symbol not in {"H", "F", "Cl", "Br", "I"}}
                row.update(status="success", cif_sha256=hashlib.sha256(content).hexdigest(), chemical_group=Composition(counts).reduced_formula,
                           composition=structure.composition.reduced_formula, atoms=len(structure))
                (args.output / "prepared-development-cifs" / (row["id"] + ".cif")).write_bytes(content)
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)
            row["parse_warnings"] = [str(w.message) for w in caught]
            rows.append(row)
            if (index + 1) % 500 == 0:
                print("Prepared historical raw", index + 1, flush=True)
    arc_rows = json.loads((args.arc_data / "records.json").read_text())
    for source in arc_rows:
        positive = source["prefix"] in {"DB12", "DB14"} and not source["prior_PU_name_or_family_hint"] and not source["whole_QMOF_name_or_family_hint"]
        if not positive and source["prefix"] not in {"DB7", "DB15"}:
            continue
        row = dict(source, partition_role="holdout", observed_label=int(positive), source_provider="ARC-" + source["prefix"],
                   source_id=Path(source["member"]).stem, doi=None, csd_family=family(Path(source["member"]).stem) if positive else None)
        if row["status"] == "success":
            path = args.arc_data / "cifs" / (row["id"] + ".cif")
            if digest(path, "sha256") != row["cif_sha256"]:
                raise ValueError("Frozen ARC CIF changed")
            shutil.copy2(path, args.output / "holdout/cifs" / path.name)
        rows.append(row)
    holdout = [r for r in rows if r["partition_role"] == "holdout"]
    counts = Counter(r["observed_label"] for r in holdout)
    if counts != {1: protocol["holdout_selection"]["expected_P_drawn"], 0: protocol["holdout_selection"]["expected_U_drawn"]}:
        raise ValueError("Fixed holdout membership counts changed")
    partition_components(rows, protocol["seed"])
    development = [r for r in rows if r["partition_role"] == "development"]
    for row in development:
        if row["status"] == "success":
            shutil.copy2(args.output / "prepared-development-cifs" / (row["id"] + ".cif"), args.output / "development/cifs" / (row["id"] + ".cif"))
    # Insufficient data is an explicit failure; never recover it by dropping
    # fixed holdout identities or changing grouping/seed inside this study.
    sufficient = all(sum(r["split"] == split and r["status"] == "success" and r["observed_label"] == label for r in development) >= minimum
                     for split, minimum in [("train", expected["minimum_train_P_and_U"]), ("validation", expected["minimum_validation_P_and_U"])] for label in [0, 1])
    sufficient = sufficient and all(len({r["group_id"] for r in development if r["split"] == split and r["status"] == "success"}) >= minimum
                     for split, minimum in [("train", expected["minimum_train_groups"]), ("validation", expected["minimum_validation_groups"])])
    shared = dict(protocol_sha256=hashes[str(args.protocol)], no_model_scores=True, preparation_sufficient=sufficient,
                  grouping_limits="Known coarse composition/CSD/exact CIF/P DOI only; incomplete publication/linker/topology annotations",
                  source_inputs_sha256=hashes)
    for role, subset in [("population", rows), ("development", development), ("holdout", holdout)]:
        path = args.output if role == "population" else args.output / role
        manifest = dict(shared, partition_role=role, records=subset)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    summary = dict(preparation_sufficient=sufficient, counts=[dict(split=key[0], label=key[1], status=key[2], n=n)
                   for key, n in sorted(Counter((r["split"], r["observed_label"], r["status"]) for r in rows).items())],
                   groups=len({r["group_id"] for r in rows}), no_model_scores=True, historical_tests_retired_into_development=True)
    if any(digest(path, "sha256") != value for path, value in hashes.items()):
        raise RuntimeError("Preparation input or executable changed")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not sufficient:
        raise SystemExit("Prepared dataset fails predeclared train/validation counts; records retained, no model fit")


if __name__ == "__main__":
    main()
