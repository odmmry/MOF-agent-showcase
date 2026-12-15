"""Check real full-ensemble fixture parity on another machine, never task accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.assessment import validate_tool_result


def graph_fingerprint(path):
    # This is our own graph emitted by the hash-checked pinned runtime, not a
    # general-purpose pickle upload interface.
    with path.open("rb") as handle:
        graph = pickle.load(handle)
    atoms, bonds, neighbors = [x.numpy() for x in graph[0]]
    edges = []
    for center in range(len(atoms)):
        edges.append(sorted((int(neighbor), *np.round(bond.astype(float), 5).tolist())
                            for neighbor, bond in zip(neighbors[center], bonds[center])))
    return {"shapes": [list(x.shape) for x in [atoms, bonds, neighbors]],
            "atoms_sha256": hashlib.sha256(atoms.astype('<f4').tobytes()).hexdigest(),
            "bonds_sha256": hashlib.sha256(bonds.astype('<f4').tobytes()).hexdigest(),
            "neighbors_sha256": hashlib.sha256(neighbors.astype('<i8').tobytes()).hexdigest(),
            "rounded_edges_ignoring_neighbor_order_sha256": hashlib.sha256(json.dumps(edges, separators=(',', ':')).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--graph-policy", choices=["legacy", "stable-v1"], default="legacy")
    parser.add_argument("--diagnose-only", action="store_true", help="Legacy-only comparison; does not assert reproducibility")
    args = parser.parse_args()
    if args.diagnose_only and args.graph_policy != "legacy":
        parser.error("The supported stable policy always requires the strict parity gate")
    filename = "stable_production_reference.json" if args.graph_policy == "stable-v1" else "synth_parity_reference.json"
    reference_path = args.reference or Path(__file__).resolve().parents[1] / "data/smoke" / filename
    document = json.loads(reference_path.read_text())
    reference = {r["name"]: r for r in document["records"]} if args.graph_policy == "stable-v1" else document
    expected = {name: r["score" if args.graph_policy == "stable-v1" else "CLscore"] for name, r in reference.items()}
    rows = json.loads(args.predictions.read_text())
    if len(rows) != len(expected) or {r["name"] for r in rows} != set(expected):
        raise ValueError("Fixture coverage differs")
    diagnostics = []
    for row in rows:
        graph_path = args.predictions.parent / row["name"] / "graphs/candidate.pickle"
        current = graph_fingerprint(graph_path)
        prior = reference.get(row["name"], {})
        scores = np.array(row.get("model_scores", []))
        prior_scores = np.array(prior.get("model_scores", []))
        details = {"name": row["name"], "score": row.get("CLscore"), "ensemble_difference": row.get("CLscore", 0) - expected[row["name"]],
                   "graph": current, "graph_fields_matching_reference": {k: current[k] == prior.get("graph", {}).get(k) for k in current}}
        if scores.shape == prior_scores.shape and scores.size:
            details["max_component_difference"] = float(abs(scores - prior_scores).max())
            details["component_RMS_difference"] = float(np.sqrt(np.mean((scores - prior_scores)**2)))
        diagnostics.append(details)
    print(json.dumps({"cross_platform_diagnostics": diagnostics}), flush=True)
    for row in rows:
        source = reference[row["name"]].get("source_file", "data/smoke/" + row["name"] + ".cif")
        fixture = Path(__file__).resolve().parents[1] / source
        if validate_tool_result("synth", row, hashlib.sha256(fixture.read_bytes()).hexdigest())["status"] != "success":
            raise ValueError("Fixture worker contract failed")
        if row.get("graph_policy", "legacy") != args.graph_policy or row["bag"] != 100:
            raise ValueError("Wrong graph policy or incomplete ensemble")
        if args.graph_policy == "stable-v1":
            if row.get("runtime_assets_sha256") != document["original_runtime_assets_sha256"]:
                raise ValueError("Stable reference uses different checkpoint/source resources")
            actual = next(item for item in diagnostics if item["name"] == row["name"])
            if not all(actual["graph_fields_matching_reference"][field] for field in ["shapes", "atoms_sha256", "rounded_edges_ignoring_neighbor_order_sha256"]):
                raise ValueError("Stable graph input differs from the frozen reference")
        if not args.diagnose_only and abs(row["CLscore"] - expected[row["name"]]) > 1e-5:
            raise ValueError("Full-model cross-platform fixture parity failed")
    print(json.dumps({"status": "legacy_diagnostic_only" if args.diagnose_only else "success", "graph_policy": args.graph_policy,
                      "parity_asserted": not args.diagnose_only, "fixtures": len(expected), "models_per_fixture": 100,
                      "absolute_tolerance": 1e-5, "scope": "implementation parity only, not MOF prediction accuracy"}))


if __name__ == "__main__":
    main()
