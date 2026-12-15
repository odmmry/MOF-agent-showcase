"""Validate a complete paper-to-crystal review and list candidates for grouped preparation."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
import warnings


DECISIONS = {"prepare", "hold_history", "hold_scope", "hold_identity", "exclude_chain"}
FIELDS = ["cod_id", "decision", "phase", "source", "location", "published_volume_A3", "reason"]
VOLUME = re.compile(rb"(?m)^_cell_volume[ \t]+([0-9]+(?:\.[0-9]+)?)(?:\([0-9]+\))?[ \t]*\r?$")


def audit(queue_path, reviews_path, originals=None):
    queue_raw = queue_path.read_bytes()
    queue = json.loads(queue_raw)
    by_id = {row["cod_id"]: row for row in queue}
    review_raw = reviews_path.read_bytes()
    reader = csv.DictReader(review_raw.decode().splitlines(), delimiter="\t")
    reviews = list(reader)
    if reader.fieldnames != FIELDS or len(by_id) != len(queue):
        raise ValueError("Invalid phase queue or review columns")
    if sorted(by_id) != sorted(row["cod_id"] for row in reviews):
        raise ValueError("Review must contain each queued COD accession once")
    rows, groups = [], set()
    for review in reviews:
        cid = review["cod_id"]
        row = by_id[cid]
        url = urlsplit(review["source"])
        decision = review["decision"]
        if (decision not in DECISIONS or url.scheme != "https" or not url.hostname or url.username
                or any(not review[field].strip() for field in ("phase", "location", "reason"))):
            raise ValueError("Invalid phase review for " + cid)
        if decision == "prepare":
            if any(row[key] for key in ("prior_host_link", "raw_exact_group_hint", "raw_composition_group_hint")):
                raise ValueError("Preparation has an unresolved source-group hint: " + cid)
            groups.add(row["group"])
        volume = review["published_volume_A3"]
        confirmed_volume = False
        if originals is not None:
            raw = (originals / (cid + ".cif")).read_bytes()
            if sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Original CIF differs from the review queue: " + cid)
            if volume:
                measured = VOLUME.findall(raw)
                if len(measured) != 1 or float(measured[0]) != float(volume):
                    raise ValueError("Published cell volume differs from the original: " + cid)
                confirmed_volume = True
        rows.append(dict(row, **{key: review[key] for key in FIELDS if key != "cod_id"},
                         published_volume_confirmed_from_original=confirmed_volume))
    return {"queue_sha256": sha256(queue_raw).hexdigest(), "reviews_sha256": sha256(review_raw).hexdigest(),
            "source_count": len({row["doi"] for row in queue}), "review_count": len(rows),
            "decision_counts": dict(Counter(row["decision"] for row in rows)),
            "originals_hash_checked": len(rows) if originals is not None else 0,
            "published_volumes_matched": sum(row["published_volume_confirmed_from_original"] for row in rows),
            "preparation_candidates": [row["cod_id"] for row in rows if row["decision"] == "prepare"],
            "preparation_group_count": len(groups), "supervised_labels_assigned": False,
            "model_scores_computed": False, "independent_split_established": False, "rows": rows}


def check_graph_inputs(report, originals, runtime):
    """Exercise the input features shared with V5 without loading model weights."""
    from importlib.metadata import version
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from mof_agent.pu_features import feature_schema_hash, graph_from_cif

    assets = {name: sha256((runtime / "mofsynth" / name).read_bytes()).hexdigest()
              for name in ("generate_crystal_graph.py", "atom_init.json")}
    receipts = []
    with TemporaryDirectory() as work:
        for record in report["rows"]:
            if record["decision"] != "prepare":
                continue
            cid = record["cod_id"]
            path = originals / (cid + ".cif")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError("Original CIF changed before graph preparation: " + cid)
            result = {"cod_id": cid, "cif_sha256": record["sha256"], "status": "failed"}
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always", UserWarning)
                try:
                    parsed = Structure.from_str(raw.decode(), fmt="cif")
                    wrapped = Structure(parsed.lattice, parsed.species, parsed.frac_coords,
                                        to_unit_cell=True).get_sorted_structure()
                    normalized = str(CifWriter(wrapped, symprec=None)).encode()
                    normalized_path = Path(work) / path.name
                    normalized_path.write_bytes(normalized)
                    result["normalized_cif_sha256"] = sha256(normalized).hexdigest()
                    graph, values, names, padding = graph_from_cif(normalized_path, runtime, cid, neighbor_policy="stable-v1")
                    if len(values) != 268 or len(set(names)) != 268:
                        raise ValueError("Unexpected V5 feature count or layout")
                    result.update(status="success", sites=len(graph[0][0]), feature_count=len(values),
                                  padded_neighbor_sites=padding, feature_schema_sha256=feature_schema_hash(names),
                                  features_sha256=sha256(json.dumps(values, allow_nan=False).encode()).hexdigest())
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
            result["warnings"] = list(dict.fromkeys(str(warning.message) for warning in observed))
            receipts.append(result)
    return {"policy": "stable-v1", "normalization": "wrapped-sorted-p1-v1", "pymatgen": version("pymatgen"),
            "graph_assets_sha256": assets, "records": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--originals", type=Path, help="Verify local originals against the frozen hashes and published cell volumes")
    parser.add_argument("--graph-runtime", type=Path, help="Also audit label-free graph inputs with the existing synthesis runtime")
    args = parser.parse_args()
    if args.graph_runtime is not None and args.originals is None:
        parser.error("--graph-runtime requires --originals")
    report = audit(args.queue, args.reviews, args.originals)
    if args.graph_runtime is not None:
        report["graph_input_checks"] = check_graph_inputs(report, args.originals, args.graph_runtime)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
