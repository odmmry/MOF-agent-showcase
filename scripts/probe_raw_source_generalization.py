"""Frozen V4 heads on exposed historical V3 raw data; post-hoc, never a new blind test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_reference import PuReference
from scripts.benchmark_mof_pu import metrics
from scripts.benchmark_pu_raw_multisource import checked_fit, sha, scalar_ensemble, reference_ensemble, numeric_predict, domain_distances

MANIFEST_SHA256 = "5ffbe24787e6fed561189a56f62133cdc10c875a4c5d95f7955cfbca66cde808"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "features", "fit", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/models/pu_stable_v1")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frozen, request = checked_fit(args.fit)
    if sha(args.data / "manifest.json") != MANIFEST_SHA256:
        raise ValueError("This probe is limited to the exact exposed V3 population")
    manifest = json.loads((args.data / "manifest.json").read_text())
    cache, baseline = (json.loads((args.features / name).read_text()) for name in ["features.json", "legacy_predictions.json"])
    for item in [cache, baseline]:
        if (item["manifest_sha256"] != MANIFEST_SHA256 or item.get("graph_policy") != "stable-v1" or
                item.get("reference_normalization") != "wrapped-sorted-p1-v1"):
            raise ValueError("Wrong cache manifest, graph or normalization")
    reference = PuReference(args.reference)
    if reference.metadata_sha256 != request["fit_configuration"]["reference_metadata_sha256"]:
        raise ValueError("Fixed comparator changed")
    if baseline["status"] != "complete" or baseline["model_assets_sha256"] != reference.metadata["backbone_assets_sha256"]:
        raise ValueError("Incomplete or wrong backbone cache")
    names = cache["feature_names"]
    if names != request["feature_names"] or cache["feature_schema_sha256"] != feature_schema_hash(names):
        raise ValueError("Descriptor schema changed")
    source = {row["id"]: row for row in manifest["records"]}
    features = {row["id"]: row for row in cache["records"]}
    scores = {row["id"]: row for row in baseline["predictions"]}
    success = {name for name, row in features.items() if row["status"] == "success"}
    if (len(source) != len(manifest["records"]) or len(features) != len(cache["records"]) or
            len(scores) != len(baseline["predictions"]) or set(features) != set(source) or set(scores) != success):
        raise ValueError("Duplicate or missing identities")
    ids = sorted(success)
    for name in ids:
        if (source[name]["status"] != "success" or features[name]["cif_sha256"] != source[name]["cif_sha256"] or
                sha(args.data / "cifs" / (name + ".cif")) != source[name]["cif_sha256"] or
                sha(args.features / "normalized-cifs" / (name + ".cif")) != features[name]["tool_cif_sha256"] or
                sha(args.features / "graphs" / (name + ".pickle")) != features[name]["graph_sha256"]):
            raise ValueError("Source/normalized CIF or graph changed")
    paths = [args.data / "manifest.json", args.features / "features.json", args.features / "legacy_predictions.json",
             args.fit / "models.json", args.fit / "domain.npz", args.fit / "frozen_fit.json", Path(__file__).resolve(),
             ROOT / "scripts/benchmark_pu_raw_multisource.py"]
    hashes = {str(path): sha(path) for path in paths}
    args.output.mkdir(parents=True)
    (args.output / "protocol_before_predictions.json").write_text(json.dumps({"scope": __doc__, "inputs_sha256": hashes,
        "no_refit_or_recalibration": True, "head_choice": "All three fixed heads reported; original primary retained",
        "metrics": "Frozen V4 validation cutoffs, all drawn denominators, provider subgroups; not a new deployment gate"}, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    pooled = np.array([features[name]["features"] for name in ids], dtype=float)
    scalar = np.array([scalar_ensemble(scores[name]) for name in ids])
    ref_scalar = np.array([reference_ensemble(scores[name]) for name in ids])
    if pooled.shape != (len(ids), 268) or not np.isfinite(pooled).all():
        raise ValueError("Wrong finite feature layout")
    primary_input = np.column_stack([pooled, np.round(scalar, 5)])
    matrices = {"pooled_graph_plus_legacy": primary_input, "pooled_graph_only": pooled,
                "composition_density_only": pooled[:, [i for i, name in enumerate(names) if name.startswith("atom_mean_") or name in {"atom_density", "mass_density"}]]}
    heads = json.loads((args.fit / "models.json").read_text())
    predictions = {key: numeric_predict(heads[key], value) for key, value in matrices.items()}
    comparator = [reference.predict(row.tolist(), names, float(old[0]), float(old[1])) for row, old in zip(pooled, ref_scalar)]
    predictions.update(fixed_reference=np.array([row["score"] for row in comparator]), original_CLscore=scalar[:, 0])
    with np.load(args.fit / "domain.npz", allow_pickle=False) as data:
        domain = {key: data[key] for key in data.files}
    distances = domain_distances(primary_input, domain)
    eligible = distances <= frozen["domain_threshold"]
    labels = np.array([source[name]["observed_label"] for name in ids])
    totals = {value: sum(row["observed_label"] == value for row in manifest["records"]) for value in [0, 1]}
    selected = predictions[frozen["primary"]] >= frozen["thresholds"][frozen["primary"]]
    report = {"scope": __doc__, "drawn": len(source), "scored": len(ids), "P_drawn": totals[1], "U_drawn": totals[0],
              "model_metrics": {key: metrics(labels, value, frozen["thresholds"][key], totals[1], totals[0]) for key, value in predictions.items()},
              "primary_operation": {"P_domain_coverage_all_drawn": float((eligible & (labels == 1)).sum() / totals[1]),
                "U_domain_coverage_all_drawn": float((eligible & (labels == 0)).sum() / totals[0]),
                "P_selected_and_eligible_all_drawn": float((eligible & selected & (labels == 1)).sum() / totals[1]),
                "U_selected_and_eligible_all_drawn": float((eligible & selected & (labels == 0)).sum() / totals[0])},
              "provider_counts_all_drawn": dict(Counter(row.get("source_subtype", "unknown") for row in manifest["records"])),
              "providers": {}, "new_blind_test": False, "model_tuning": "none", "deployment_qualified": False}
    for provider in sorted({source[name].get("source_subtype", "unknown") for name in ids}):
        mask = np.array([source[name].get("source_subtype", "unknown") == provider for name in ids])
        u = mask & (labels == 0)
        if u.any():
            report["providers"][provider] = {"scored_U": int(u.sum()), "domain_fraction_scored_U": float(eligible[u].mean()),
                "selected_fraction_scored_U": float(selected[u].mean()), "selected_and_eligible_fraction_scored_U": float((selected[u] & eligible[u]).mean())}
    output = [dict(id=name, observed_label=int(labels[i]), provider=source[name].get("source_subtype"),
                  scores={key: float(values[i]) for key, values in predictions.items()},
                  domain_distance=float(distances[i]), out_of_domain=bool(not eligible[i])) for i, name in enumerate(ids)]
    if any(sha(path) != value for path, value in hashes.items()):
        raise RuntimeError("Probe input or source changed during evaluation")
    checked_fit(args.fit)
    for name, value in [("metrics.json", report), ("predictions.json", output)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
