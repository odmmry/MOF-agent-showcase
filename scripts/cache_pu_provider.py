"""Cache frozen V5 inputs, reusing only verified byte-identical historical computations."""
import argparse
import copy
import json
from pathlib import Path
import pickle
import shutil
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_features import graph_from_cif, FEATURE_VERSION, feature_schema_hash
from mof_agent.synth import SynthPredictor
from scripts.benchmark_pu_provider import checked_manifest, checked_fit, sha, load, FROZEN
from scripts.benchmark_pu_raw_multisource import scalar_ensemble
from scripts.cache_pu_features import save


class ReuseIntegrityError(ValueError):
    pass


def reuse_header(root, configuration):
    features, baseline = (load(root / name) for name in ["features.json", "legacy_predictions.json"])
    pinned = configuration["reusable_caches"].get(features["manifest_sha256"])
    if (not pinned or sha(root / "features.json") != pinned["features_sha256"]
            or sha(root / "legacy_predictions.json") != pinned["legacy_predictions_sha256"]
            or baseline["manifest_sha256"] != features["manifest_sha256"] or baseline["status"] != "complete"
            or baseline["model_assets_sha256"] != configuration["backbone_assets_sha256"]):
        raise ReuseIntegrityError("Unpinned, incomplete or changed historical cache")
    for value in [features, baseline]:
        if value["graph_policy"] != "stable-v1" or value["reference_normalization"] != "wrapped-sorted-p1-v1":
            raise ReuseIntegrityError("Historical graph/normalization mismatch")
    if features["feature_schema_sha256"] != feature_schema_hash(features["feature_names"]):
        raise ReuseIntegrityError("Historical descriptor schema mismatch")
    for name in ["mof_agent/pu_features.py", "mof_agent/neighbors.py", "mof_agent/synth.py"]:
        if sha(root.parent / "source" / name) != sha(ROOT / name):
            raise ReuseIntegrityError("Historical science code differs: " + name)
    fm = {row["id"]: row for row in features["records"]}
    sm = {row["id"]: row for row in baseline["predictions"]}
    if len(fm) != len(features["records"]) or len(sm) != len(baseline["predictions"]) or set(sm) != {cid for cid, row in fm.items() if row["status"] == "success"}:
        raise ReuseIntegrityError("Historical identity coverage mismatch")
    return dict(root=root, features=fm, scores=sm, names=features["feature_names"],
                hashes={str(root / name): sha(root / name) for name in ["features.json", "legacy_predictions.json"]})


def reusable_record(source, normalized_sha, cache):
    cid = source["id"]
    feature = cache["features"].get(cid)
    if not feature or feature["status"] != "success" or feature["cif_sha256"] != source["cif_sha256"] or feature["tool_cif_sha256"] != normalized_sha:
        return None
    root = cache["root"]
    if (sha(root / "normalized-cifs" / (cid + ".cif")) != normalized_sha
            or sha(root / "graphs" / (cid + ".pickle")) != feature["graph_sha256"]):
        raise ReuseIntegrityError("Reused normalized CIF or graph changed")
    vector = np.asarray(feature["features"], dtype=float)
    if vector.shape != (268,) or not np.isfinite(vector).all():
        raise ReuseIntegrityError("Invalid reused descriptors")
    prediction = cache["scores"][cid]
    scalar_ensemble(prediction)
    return copy.deepcopy(feature), copy.deepcopy(prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "runtime", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/pu_raw_provider_fit_v5.json")
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--reuse-cache", type=Path, nargs="*", default=[])
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        raise ValueError("Positive batch size and a new output directory required")
    if args.protocol.read_bytes() != (FROZEN / "fit_protocol_before_cache.json").read_bytes():
        raise ValueError("Changed pre-cache fit configuration")
    config = load(args.protocol)
    role = load(args.data / "manifest.json").get("partition_role")
    if role == "holdout":
        if args.fit is None:
            raise ValueError("Holdout model cache requires pre-holdout frozen fit")
        checked_fit(args.fit)
        if args.reuse_cache:
            raise ValueError("Fresh held-out providers must not use historical cached predictions")
    elif role != "development":
        raise ValueError("Wrong data role")
    manifest = checked_manifest(args.data / "manifest.json", config, role)
    if sha(args.runtime / "assets.json") != config["backbone_assets_sha256"]:
        raise ValueError("Wrong frozen 100-model assets")
    reuses = [reuse_header(path, config) for path in args.reuse_cache]
    paths = [args.protocol, args.data / "manifest.json", Path(__file__).resolve(), ROOT / "scripts/cache_pu_features.py"]
    guards = {str(path): sha(path) for path in paths}
    for cache in reuses:
        guards.update(cache["hashes"])
    code = ["mof_agent/pu_features.py", "mof_agent/neighbors.py", "mof_agent/synth.py"]
    guards.update({str(ROOT / name): sha(ROOT / name) for name in code})
    args.output.mkdir(parents=True)
    for name in ["graphs", "normalized-cifs"]:
        (args.output / name).mkdir()
    save(args.output / "request.json", dict(manifest_sha256=sha(args.data / "manifest.json"), graph_policy="stable-v1", reference_normalization="wrapped-sorted-p1-v1",
        bag=100, batch_size=args.batch_size, program_sha256=sha(Path(__file__)), inputs_sha256=guards, model_assets_sha256=config["backbone_assets_sha256"], role=role,
        reuse_policy="Exact source and normalized bytes, graph, code, model and frozen cache hashes; no new model fitting"))
    predictor = SynthPredictor(args.runtime, bag=100, graph_policy="stable-v1")
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    records, predictions, reused, names = [], {}, [], None
    started = time.monotonic()
    for index, source in enumerate(manifest["records"]):
        result = dict(id=source["id"], status="failed")
        try:
            if source["status"] != "success":
                raise ValueError("CIF preparation failed: " + source.get("error", "unknown"))
            path = args.data / "cifs" / (source["id"] + ".cif")
            if sha(path) != source["cif_sha256"]:
                raise ReuseIntegrityError("Frozen V5 source CIF changed")
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always")
                structure = Structure.from_file(path)
                normalized = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                tool = args.output / "normalized-cifs" / path.name
                tool.write_text(str(CifWriter(normalized, symprec=None)))
                digest = sha(tool)
                matches = [(cache, reusable_record(source, digest, cache)) for cache in reuses]
                hits = [(cache, value) for cache, value in matches if value is not None]
                if len(hits) > 1:
                    first = hits[0][1]
                    if any(value != first for _, value in hits[1:]):
                        raise ReuseIntegrityError("Conflicting historical computations; do not select by score")
                if hits:
                    cache, (result, prediction) = hits[0]
                    shutil.copy2(cache["root"] / "graphs" / (source["id"] + ".pickle"), args.output / "graphs" / (source["id"] + ".pickle"))
                    predictions[source["id"]] = prediction
                    current_names = cache["names"]
                    reused.append(dict(id=source["id"], cache=str(cache["root"]), source_cif_sha256=source["cif_sha256"], normalized_cif_sha256=digest, graph_sha256=result["graph_sha256"]))
                else:
                    graph, vector, current_names, padding = graph_from_cif(tool, args.runtime, source["id"], neighbor_policy="stable-v1")
                    graph_path = args.output / "graphs" / (source["id"] + ".pickle")
                    graph_path.write_bytes(pickle.dumps(graph))
                    result.update(status="success", features=vector, cif_sha256=source["cif_sha256"], tool_cif_sha256=digest,
                        graph_sha256=sha(graph_path), padded_neighbor_sites=padding, warnings=[str(w.message) for w in observed])
            if names is not None and current_names != names:
                raise ReuseIntegrityError("Feature layout changed across candidates")
            names = current_names
        except ReuseIntegrityError:
            raise
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        records.append(result)
        if (index + 1) % 100 == 0:
            print("V5 feature rows", index + 1, "reused", len(reused), "seconds", round(time.monotonic() - started, 1), flush=True)
    if names is None:
        raise ValueError("No graph could be generated")
    header = dict(manifest_sha256=sha(args.data / "manifest.json"), graph_policy="stable-v1", reference_normalization="wrapped-sorted-p1-v1")
    save(args.output / "features.json", dict(header, feature_version=FEATURE_VERSION, feature_names=names, feature_schema_sha256=feature_schema_hash(names),
        program_sha256=sha(Path(__file__)), feature_program_sha256=sha(ROOT / "mof_agent/pu_features.py"), records=records))
    save(args.output / "reused_predictions.json", reused)
    remaining = [r for r in records if r["status"] == "success" and r["id"] not in predictions]
    for offset in range(0, len(remaining), args.batch_size):
        chosen = remaining[offset:offset + args.batch_size]
        items = [pickle.loads((args.output / "graphs" / (row["id"] + ".pickle")).read_bytes()) for row in chosen]
        inputs, _, ids = predictor.data.collate_pool(items)
        models = predictor._models(inputs[0].shape[-1], inputs[1].shape[-1])
        with predictor.torch.no_grad():
            matrix = np.array([predictor.torch.exp(model(*inputs))[:, 1].numpy() for model in models])
        if matrix.shape != (100, len(ids)) or not np.isfinite(matrix).all():
            raise ValueError("Incomplete finite 100-model forward pass")
        for i, cid in enumerate(ids):
            predictions[cid] = dict(id=cid, bag=100, model_scores=matrix[:, i].astype(float).tolist(), CLscore=float(matrix[:, i].mean()), ensemble_std=float(matrix[:, i].std()))
        save(args.output / "legacy_predictions.json", dict(header, model_revision=predictor.manifest["revision"], model_assets_sha256=config["backbone_assets_sha256"],
            status="complete" if offset + len(chosen) == len(remaining) else "running", predictions=[predictions[key] for key in sorted(predictions)]))
        print("V5 total scored", len(predictions), "fresh", min(offset + len(chosen), len(remaining)), "of", len(remaining), "seconds", round(time.monotonic() - started, 1), flush=True)
    if not remaining:
        save(args.output / "legacy_predictions.json", dict(header, model_revision=predictor.manifest["revision"], model_assets_sha256=config["backbone_assets_sha256"], status="complete", predictions=[predictions[key] for key in sorted(predictions)]))
    if any(sha(path) != value for path, value in guards.items()):
        raise RuntimeError("Cache source/input changed during computation")
    if role == "holdout":
        checked_fit(args.fit)
    save(args.output / "completed.json", dict(all_rows=len(records), scored=len(predictions), reused=len(reused), fresh=len(remaining), seconds=time.monotonic() - started,
        role=role, no_new_head_fitted=True, no_source_input_changes=True))


if __name__ == "__main__":
    main()
