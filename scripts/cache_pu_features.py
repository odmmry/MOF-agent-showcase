"""Generate features and original-weight 100-model scores for an explicit graph policy."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_features import graph_from_cif, FEATURE_VERSION, feature_schema_hash
from mof_agent.synth import SynthPredictor


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--graph-policy", choices=["legacy", "stable-v1"], default="legacy")
    parser.add_argument("--reference-normalization", choices=["none", "wrapped-sorted-p1-v1"], default="none")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    manifest = json.loads((args.data / "manifest.json").read_text())
    manifest_sha256 = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    graphs = args.output / "graphs"
    graphs.mkdir()
    normalized_inputs = args.output / "normalized-cifs"
    if args.reference_normalization != "none":
        normalized_inputs.mkdir()
    predictor = SynthPredictor(args.runtime, bag=100, graph_policy=args.graph_policy)
    save(args.output / "request.json", {"manifest_sha256": manifest_sha256, "graph_policy": args.graph_policy,
         "bag": 100, "batch_size": args.batch_size, "reference_normalization": args.reference_normalization,
         "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "model_assets_sha256": hashlib.sha256((args.runtime / "assets.json").read_bytes()).hexdigest()})
    records, names = [], None
    started = time.monotonic()
    for index, source in enumerate(manifest["records"]):
        result = {"id": source["id"], "status": "failed"}
        try:
            if source["status"] != "success":
                raise ValueError("CIF preparation failed: " + source.get("error", "unknown"))
            cif = args.data / "cifs" / (source["id"] + ".cif")
            if hashlib.sha256(cif.read_bytes()).hexdigest() != source["cif_sha256"]:
                raise ValueError("Frozen CIF hash changed")
            tool_cif = cif
            if args.reference_normalization == "wrapped-sorted-p1-v1":
                from pymatgen.core import Structure
                from pymatgen.io.cif import CifWriter
                structure = Structure.from_file(cif)
                normalized = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                tool_cif = normalized_inputs / (source["id"] + ".cif")
                tool_cif.write_text(str(CifWriter(normalized, symprec=None)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                graph, features, current_names, padded_sites = graph_from_cif(tool_cif, args.runtime, source["id"], neighbor_policy=args.graph_policy)
            if names is not None and current_names != names:
                raise ValueError("Feature schema changed between candidates")
            names = current_names
            path = graphs / (source["id"] + ".pickle")
            path.write_bytes(pickle.dumps(graph))
            result.update(status="success", features=features, cif_sha256=source["cif_sha256"],
                          tool_cif_sha256=hashlib.sha256(tool_cif.read_bytes()).hexdigest(),
                          graph_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          padded_neighbor_sites=padded_sites, warnings=[str(w.message) for w in caught])
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        records.append(result)
        if (index + 1) % 100 == 0:
            print("Feature candidates", index + 1, "elapsed", round(time.monotonic() - started, 1), flush=True)
    if hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest() != manifest_sha256:
        raise ValueError("Frozen manifest changed during feature generation")
    result = {"manifest_sha256": manifest_sha256, "graph_policy": args.graph_policy,
              "reference_normalization": args.reference_normalization,
              "feature_version": FEATURE_VERSION, "feature_names": names, "feature_schema_sha256": feature_schema_hash(names),
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "feature_program_sha256": hashlib.sha256(Path(graph_from_cif.__code__.co_filename).read_bytes()).hexdigest(),
              "records": records}
    save(args.output / "features.json", result)
    successful = [r for r in records if r["status"] == "success"]
    predictions = []
    for offset in range(0, len(successful), args.batch_size):
        selected = successful[offset:offset + args.batch_size]
        items = [pickle.loads((graphs / (r["id"] + ".pickle")).read_bytes()) for r in selected]
        inputs, _, ids = predictor.data.collate_pool(items)
        models = predictor._models(inputs[0].shape[-1], inputs[1].shape[-1])
        scores = []
        with predictor.torch.no_grad():
            for model in models:
                scores.append(predictor.torch.exp(model(*inputs))[:, 1].numpy())
        matrix = np.array(scores)
        if matrix.shape != (100, len(ids)) or not np.isfinite(matrix).all():
            raise ValueError("Invalid baseline ensemble coverage")
        for index, name in enumerate(ids):
            predictions.append({"id": name, "CLscore": float(matrix[:, index].mean()),
                                "ensemble_std": float(matrix[:, index].std()), "bag": 100,
                                "model_scores": matrix[:, index].astype(float).tolist()})
        save(args.output / "legacy_predictions.json", {"manifest_sha256": result["manifest_sha256"],
             "graph_policy": args.graph_policy,
             "reference_normalization": args.reference_normalization,
             "model_revision": predictor.manifest["revision"], "model_assets_sha256": hashlib.sha256((args.runtime / "assets.json").read_bytes()).hexdigest(),
             "status": "complete" if offset + len(selected) == len(successful) else "running",
             "predictions": predictions})
        print("Legacy predictions", len(predictions), "/", len(successful), "elapsed", round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    main()
