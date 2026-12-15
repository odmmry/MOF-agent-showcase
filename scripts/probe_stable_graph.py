"""Test a distinct stable-neighbor policy with unchanged original checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.neighbors import STABLE_POLICY
from mof_agent.pu_features import graph_from_cif
from mof_agent.synth import SynthPredictor
from check_synth_fixture_results import graph_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    predictor = SynthPredictor(args.runtime, bag=100)
    records = []
    for path in sorted((Path(__file__).resolve().parents[1] / "data/smoke").glob("*.cif")):
        graph, _, _, _ = graph_from_cif(path, args.runtime, path.stem, neighbor_policy="stable-v1")
        graph_path = args.output / (path.stem + ".pickle")
        graph_path.write_bytes(pickle.dumps(graph))
        inputs, _, _ = predictor.data.collate_pool([graph])
        models = predictor._models(inputs[0].shape[-1], inputs[1].shape[-1])
        with predictor.torch.no_grad():
            scores = [float(predictor.torch.exp(model(*inputs))[0, 1]) for model in models]
        records.append({"name": path.stem, "score": float(np.mean(scores)), "model_scores": scores,
                        "cif_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "graph": graph_fingerprint(graph_path)})
    result = {"policy": STABLE_POLICY, "scope": "experimental preprocessing reproducibility, not task-effect validation",
              "original_runtime_assets_sha256": hashlib.sha256((args.runtime / "assets.json").read_bytes()).hexdigest(),
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "records": records}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if reference["policy"] != STABLE_POLICY or reference["original_runtime_assets_sha256"] != result["original_runtime_assets_sha256"]:
            raise ValueError("Different graph policy or checkpoint resources")
        prior = {r["name"]: r for r in reference["records"]}
        checks = []
        for row in records:
            old = prior[row["name"]]
            checks.append({"name": row["name"], "difference": abs(row["score"] - old["score"]),
                           "same_input": row["cif_sha256"] == old["cif_sha256"],
                           "neighbor_edges_match": row["graph"]["rounded_edges_ignoring_neighbor_order_sha256"] == old["graph"]["rounded_edges_ignoring_neighbor_order_sha256"]})
        print(json.dumps({"checks": checks, "absolute_tolerance": 1e-5}), flush=True)
        if not all(c["same_input"] and c["neighbor_edges_match"] and c["difference"] <= 1e-5 for c in checks):
            raise ValueError("Stable graph cross-platform parity failed")
    print(json.dumps({"policy": STABLE_POLICY, "scores": [{"name": r["name"], "score": r["score"]} for r in records]}), flush=True)


if __name__ == "__main__":
    main()
