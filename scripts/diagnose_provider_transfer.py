"""Replay provider transfer on the frozen V5 development cache only."""
import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from scripts.benchmark_pu_provider import ROOT, FROZEN, checked_manifest, dump, load, sha
from scripts.benchmark_pu_raw_multisource import domain_distances, scalar_ensemble
from scripts.calibrate_pu_raw_domain import leave_identity_out_distances
from scripts.provider_pu_methods import balanced_provider_group_weights, provider_budget_threshold

HEADS = {"graph_plus_legacy": 270, "graph_only": 268}
PROTOCOL = {
    "scope": "Development-only diagnostic on already exposed V5 cached features; no ARC inference or calibration",
    "roles": "Evaluate all held-source U and original validation P. Exclude every evaluation identity group, including failures, from train and U calibration. Keep failures in denominators.",
    "coverage": "Feature/domain only; no new CIF parsing or deployment eligibility check",
    "calibration": "Per-head threshold fitted on retained validation U with frozen V5 10% provider budget",
    "domain": "For each head, five nearest training neighbors, normalized RMS; 95th percentile of train leave-group-out distances",
    "arms": HEADS,
    "preparation_failure_policy": "Providers with no scored U are listed without training; zero coverage and unknown AUC",
}


def load_cache(data, cache, original_fit):
    request = load(original_fit / "request.json")
    config = load(FROZEN / "fit_protocol_before_cache.json")
    protocol_path = ROOT / "configs/pu_raw_provider_v5.json"
    protocol = load(protocol_path)
    if (request["fit_configuration"] != config or request["data_protocol"] != protocol
            or sha(protocol_path) != config["data_protocol_sha256"]
            or importlib.metadata.version("catboost") != config["catboost_version"]):
        raise ValueError("V5 configuration, protocol or CatBoost version differs from frozen request")
    registry = load(FROZEN / "fit_freeze_record_before_holdout.json")
    if sha(original_fit / "request.json") != registry["resources_sha256"]["request.json"]:
        raise ValueError("Original fit request differs from frozen registry")
    paths = [data / "manifest.json", *(cache / name for name in ("features.json", "legacy_predictions.json", "completed.json"))]
    for path in paths:
        matches = [v for key, v in request["inputs_sha256"].items() if Path(key).name == path.name]
        if matches != [sha(path)]:
            raise ValueError("Cache input differs from the frozen original fit: " + path.name)
    manifest = checked_manifest(paths[0], config, "development")
    f, p, done = map(load, paths[1:])
    scored = {row["id"]: row for row in f["records"] if row["status"] == "success"}
    legacy = {row["id"]: row for row in p["predictions"]}
    if (done["role"] != "development" or done["scored"] != len(scored)
            or not done["no_source_input_changes"] or set(scored) != set(legacy)):
        raise ValueError("Development cache incomplete")
    ids = sorted(scored)
    x = np.asarray([scored[cid]["features"] for cid in ids], dtype=float)
    old = np.asarray([scalar_ensemble(legacy[cid]) for cid in ids], dtype=float)
    if x.shape != (len(ids), 268) or old.shape != (len(ids), 2) or not np.isfinite(x).all() or not np.isfinite(old).all():
        raise ValueError("Invalid cached predictor matrix")
    return manifest["records"], ids, np.column_stack((x, np.round(old, config["legacy_decimal_places"]))), config, protocol


def fold_rows(rows, source):
    held = [row for row in rows if row["observed_label"] == 0 and row["source_provider"] == source]
    p = [r for r in rows if r["split"] == "validation" and r["observed_label"] == 1]
    test = p + held
    test_groups = {r["group_id"] for r in test}
    train = [r for r in rows if r["split"] == "train" and r["group_id"] not in test_groups]
    calibration = [r for r in rows if r["split"] == "validation" and r["observed_label"] == 0 and r["group_id"] not in test_groups]
    return train, calibration, test


def count_results(rows, scores, distance, cutoff, domain_cutoff):
    values = {}
    for label, name in ((1, "P"), (0, "U")):
        drawn = sum(r["observed_label"] == label for r in rows)
        selected = [v for v in scores if v["observed_label"] == label]
        inside = sum(distance[v["id"]] <= domain_cutoff for v in selected)
        chosen = sum(v["score"] >= cutoff for v in selected)
        both = sum(v["score"] >= cutoff and distance[v["id"]] <= domain_cutoff for v in selected)
        values[name] = dict(drawn=drawn, scored=len(selected), domain=inside, selected=chosen,
                            selected_and_domain=both, domain_fraction=inside/drawn,
                            selected_and_domain_fraction=both/drawn)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "original-fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows, ids, matrix, config, protocol = load_cache(args.data, args.cache, args.original_fit)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "protocol.json", dict(PROTOCOL, run_source_sha256=sha(Path(__file__)),
         fit_request_sha256=sha(args.original_fit / "request.json"), input_rows=len(rows),
         scored_rows=len(ids), params=protocol["model_plan"]["primary_parameters"]))
    idx = {cid: i for i, cid in enumerate(ids)}
    providers = sorted({r["source_provider"] for r in rows if r["observed_label"] == 0})
    by_source = {}
    for source in providers:
        train, calibration, test = fold_rows(rows, source)
        training, cal, evaluation = ([r for r in partition if r["id"] in idx]
                                     for partition in (train, calibration, test))
        labels = [r["observed_label"] for r in evaluation]
        counts = dict(train=dict(Counter(str(r["observed_label"]) for r in training)),
                      calibration_U=len(cal), test_drawn=dict(Counter(str(r["observed_label"]) for r in test)),
                      test_scored=dict(Counter(map(str, labels))))
        fold = dict(counts=counts, arms={})
        by_source[source] = fold
        if 0 not in labels:
            fold["status"] = "no_scored_U"
            dump(args.output / "partial.json", by_source)
            continue
        fold["status"] = "scored"
        weights = balanced_provider_group_weights(training)
        groups = [r["group_id"] for r in training]
        train_matrix, cal_matrix, eval_matrix = (matrix[[idx[r["id"]] for r in partition]]
                                                for partition in (training, cal, evaluation))
        manifest = dict(train_ids=[r["id"] for r in training], calibration_ids=[r["id"] for r in cal],
                        test_drawn_ids=[r["id"] for r in test])
        dump(args.output / (source + "-fold.json"), manifest)
        for name, dimensions in HEADS.items():
            t, v, q = (a[:, :dimensions] for a in (train_matrix, cal_matrix, eval_matrix))
            mean, scale = t.mean(axis=0), t.std(axis=0)
            scale[scale < 1e-12] = 1.0
            t_scaled = (t - mean) / scale
            model = CatBoostClassifier(**protocol["model_plan"]["primary_parameters"])
            model.fit(t_scaled, [r["observed_label"] for r in training], sample_weight=weights)
            calibration_scores = model.predict_proba((v - mean) / scale)[:, 1]
            cutoff, budget = provider_budget_threshold(cal, calibration_scores, config["validation_U_budget"])
            domain_cutoff = float(np.quantile(leave_identity_out_distances(t_scaled, groups).mean(axis=1)/np.sqrt(dimensions), .95))
            distances = domain_distances(q, dict(mean=mean, scale=scale, train_scaled=t_scaled))
            score = model.predict_proba((q - mean)/scale)[:, 1]
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite frozen-source scores")
            predictions = [dict(id=r["id"], observed_label=r["observed_label"], group_id=r["group_id"],
                                score=float(s), domain_distance=float(d))
                           for r, s, d in zip(evaluation, score, distances)]
            operation = count_results(test, predictions, {r["id"]: r["domain_distance"] for r in predictions}, cutoff, domain_cutoff)
            fold["arms"][name] = dict(source_auc=float(roc_auc_score(labels, score)), cutoff=cutoff,
                                      validation_budget=budget, domain_cutoff=domain_cutoff, operation=operation)
            dump(args.output / (source + "-" + name + "-predictions.json"), predictions)
            dump(args.output / "partial.json", by_source)
            print(source, name, "AUC", fold["arms"][name]["source_auc"], flush=True)
    dump(args.output / "metrics.json", by_source)


if __name__ == "__main__":
    main()
