"""Bounded-process graph/descriptor generation for explicitly versioned policies."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import warnings

from .pu_features import graph_from_cif


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--cif", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--policy", choices=["legacy", "stable-v1"], required=True)
    args = parser.parse_args()
    graph, values, names, padded = graph_from_cif(args.cif, args.runtime, "candidate", neighbor_policy=args.policy)
    if padded:
        warnings.warn(f"{padded} sites have fewer than 12 neighbors within 8 Angstrom")
    with args.output.open("xb") as handle:
        pickle.dump(graph, handle)
    if args.features:
        result = {"cif_sha256": hashlib.sha256(args.cif.read_bytes()).hexdigest(), "graph_policy": args.policy,
                  "features": values, "feature_names": names, "padded_sites": padded}
        with args.features.open("x") as handle:
            handle.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
