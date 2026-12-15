"""Development-only graph-forward diagnostic; not CIF or deployment qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.synth import SynthPredictor
from scripts.benchmark_pu_raw_multisource import checked_manifest, numeric_predict, scalar_ensemble, sha


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def distance(vector, domain):
    distances = np.sqrt(np.mean((domain["train_scaled"] - (vector - domain["mean"]) / domain["scale"]) ** 2, axis=1))
    return float(np.partition(distances, 4)[:5].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "features", "fit", "runtime", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--frozen-fit-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.fit / "frozen_fit.json") != args.frozen_fit_sha256:
        raise ValueError("Unexpected frozen development fit")
    frozen = json.loads((args.fit / "frozen_fit.json").read_text())
    request = json.loads((args.fit / "request.json").read_text())
    manifest = checked_manifest(args.data / "manifest.json", request["fit_configuration"]["development_manifest_sha256"], "development")
    rows = {row["id"]: row for row in manifest["records"]}
    validations = json.loads((args.fit / "validation_predictions.json").read_text())
    primary = frozen["primary"]
    ids = set(request["scalar_aggregation"]["quantized_input_changed_IDs"])
    ids.update(row["id"] for row in sorted(validations, key=lambda row: (abs(row["scores"][primary] - frozen["thresholds"][primary]), row["id"]))[:4])
    ids.update(row["id"] for row in sorted(validations, key=lambda row: (abs(row["domain_distance"] - frozen["domain_threshold"]), row["id"]))[:4])
    ids = sorted(ids)
    if not ids or any(name not in rows or rows[name]["split"] not in {"train", "validation"} for name in ids):
        raise ValueError("Only frozen development identities may enter this diagnostic")
    paths = [args.fit / name for name in ["frozen_fit.json", "models.json", "domain.npz", "request.json", "validation_predictions.json"]]
    paths += [args.features / "features.json", args.features / "legacy_predictions.json", Path(__file__).resolve(),
              ROOT / "scripts/benchmark_pu_raw_multisource.py", ROOT / "mof_agent/synth.py", args.runtime / "assets.json"]
    identities = {str(path): sha(path) for path in paths}
    if sha(args.fit / "models.json") != frozen["model_sha256"] or sha(args.fit / "domain.npz") != frozen["domain_sha256"]:
        raise ValueError("Fitted numeric resources changed")
    features = {row["id"]: row for row in json.loads((args.features / "features.json").read_text())["records"]}
    scores = {row["id"]: row for row in json.loads((args.features / "legacy_predictions.json").read_text())["predictions"]}
    for name in ids:
        if sha(args.features / "graphs" / (name + ".pickle")) != features[name]["graph_sha256"]:
            raise ValueError("Cached graph changed")
    protocol = {"scope": __doc__, "selection": "Every development aggregation-sensitive identity plus four validation cutoff-nearest and four domain-boundary-nearest identities; no outcome-based filtering",
                "ids": ids, "inputs_sha256": identities, "primary_aggregation": "float64 scalars then original five decimals",
                "qualification": False, "holdout_inference": False}
    args.output.mkdir(parents=True)
    save(args.output / "protocol_before_forward.json", protocol)
    (args.output / "executed_source.py").write_bytes(Path(__file__).read_bytes())
    predictor = SynthPredictor(args.runtime, bag=100, graph_policy="stable-v1")
    head = json.loads((args.fit / "models.json").read_text())[primary]
    with np.load(args.fit / "domain.npz", allow_pickle=False) as data:
        domain = {name: data[name] for name in data.files}
    results = []
    for name in ids:
        result = {"id": name, "split": rows[name]["split"], "status": "failed"}
        try:
            graph = pickle.loads((args.features / "graphs" / (name + ".pickle")).read_bytes())
            # Same collate/inference helper as production, one graph at a time.
            individual, _ = predictor._score_graph(graph)
            single = np.array([np.mean(individual), np.std(individual)])
            cached = scalar_ensemble(scores[name])
            pooled = features[name]["features"]
            cached_vector = np.r_[pooled, np.round(cached, 5)]
            single_vector = np.r_[pooled, np.round(single, 5)]
            cached_score, single_score = numeric_predict(head, np.array([cached_vector, single_vector]))
            cached_distance, single_distance = distance(cached_vector, domain), distance(single_vector, domain)
            result.update(status="success", cached_scalar_inputs=cached.tolist(), single_scalar_inputs=single.tolist(),
                          max_checkpoint_score_difference=float(np.max(np.abs(np.asarray(individual) - scores[name]["model_scores"]))),
                          quantized_inputs_changed=bool((np.round(cached, 5) != np.round(single, 5)).any()),
                          cached_primary=float(cached_score), single_primary=float(single_score),
                          primary_difference=float(abs(cached_score - single_score)),
                          domain_distance_difference=abs(cached_distance - single_distance),
                          selected_changed=bool((cached_score >= frozen["thresholds"][primary]) != (single_score >= frozen["thresholds"][primary])),
                          domain_flag_changed=bool((cached_distance > frozen["domain_threshold"]) != (single_distance > frozen["domain_threshold"])))
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        results.append(result)
        save(args.output / (name + ".json"), result)
        print(name, result["status"], result.get("primary_difference"), flush=True)
    if any(sha(path) != expected for path, expected in identities.items()):
        raise RuntimeError("Inputs/program changed during graph-forward audit")
    successful = [row for row in results if row["status"] == "success"]
    summary = {"scope": __doc__, "rows": len(results), "successful": len(successful),
               "failed": [row["id"] for row in results if row["status"] != "success"],
               "quantized_input_changes": sum(row["quantized_inputs_changed"] for row in successful),
               "max_primary_difference": max((row["primary_difference"] for row in successful), default=None),
               "max_domain_distance_difference": max((row["domain_distance_difference"] for row in successful), default=None),
               "selection_changes": sum(row["selected_changed"] for row in successful),
               "domain_flag_changes": sum(row["domain_flag_changed"] for row in successful),
               "runtime_qualified": False, "holdout_inference": False,
               "caveat": "Same stored graphs and platform only; no raw CIF replay, cross-platform proof, source accuracy or deployment qualification. Numeric deviations are diagnostics, not silently treated as a passed gate."}
    save(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    if len(successful) != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
