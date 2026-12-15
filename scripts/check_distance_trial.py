"""Recompute archived 0.75 comparisons and paired, group-resampled AUC differences."""
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.stats import rankdata

ROOT = Path("reports/2026-12-15/distance")


def read(path):
    return json.loads(path.read_text())


def auc(y, s):
    p = y.sum()
    return (rankdata(s)[y].sum() - p*(p+1)/2) / (p*(len(y)-p))


def check(rows, expected, groups):
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids) == len(groups)
    y = np.array([r["observed_label"] == 1 for r in rows])
    labels = np.array(["P" if r["observed_label"] else r["source_provider"] for r in rows])
    s = {k: np.array([r[k] for r in rows]) for k in ("old","v5","distance","fusion")}
    assert np.allclose(s["fusion"], (s["v5"]+s["distance"])/2, atol=1e-14, rtol=0)
    for key, scores in s.items():
        assert np.all((scores >= 0) & (scores <= 1))
        assert abs(auc(y,scores)-expected[key]["auc"]) < 1e-12
        for label in set(labels):
            mask = labels == label
            assert mask.sum() == expected["total"][label]
            assert (scores[mask] >= .75).sum() == expected[key]["selected"][label]
    rng = np.random.default_rng(42)
    group_ids, indexes = np.unique([groups[i] for i in ids], return_inverse=True)
    blocks = [np.flatnonzero(indexes == i) for i in range(len(group_ids))]
    deltas = []
    selection_deltas = []
    change = (s["distance"] >= .75).astype(int) - (s["v5"] >= .75).astype(int)
    for _ in range(2000):
        subset = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        if len(set(y[subset])) == 2:
            selection_deltas.append([change[subset][mask].sum() for mask in (y[subset], ~y[subset])])
            deltas.append(auc(y[subset],s["distance"][subset])-auc(y[subset],s["v5"][subset]))
    return dict(groups=len(blocks), valid_draws=len(deltas),
                delta_selected_P_U_95=np.percentile(selection_deltas,[2.5,97.5],axis=0).tolist(),
                delta_auc_95=np.percentile(deltas,[2.5,97.5]).tolist())


def main():
    plan = read(ROOT/"plan.json")
    assert sha256(Path("scripts/pu_distance_trial.py").read_bytes()).hexdigest() == plan["script_sha256"]
    summaries = read(ROOT/"summary.json")
    data = read(ROOT/"scores.json")
    previous = set()
    for name, path in [
        ("development","2026-11-16/provider-v5-development-fit/validation_predictions.json"),
        ("historical","2026-11-16/provider-v5-holdout/predictions.json"),
        ("pilot","2026-12-07/outside-cohort-pilot/results.json"),
        ("additional","2026-12-15/distance/reference.json"),
    ]:
        raw = read(Path("reports")/path)
        if name == "pilot":
            raw = raw["rows"]
        if name == "additional":
            assert [r["id"] for r in raw] == [r["id"] for r in plan["rows"]]
            assert all(r["id"] not in previous for r in raw if not r["observed_label"])
        lookup = {r["id"]:r for r in raw if r.get("status","scored") == "scored"}
        previous.update(lookup)
        for r in data[name]:
            orig = lookup[r["id"]]
            assert all(r[k] == orig[k] for k in ("observed_label","source_provider"))
            if "scores" in orig:
                assert r["v5"] == orig["scores"]["catboost_graph_plus_legacy"]
                assert r["old"] == orig["scores"]["original_CLscore"]
            else:
                assert (r["v5"],r["old"]) == (orig["v5"],orig["old"])
        if name == "historical":
            # Post-hoc diagnostic, never deploy these thresholds.
            for key in ("old", "v5", "distance", "fusion"):
                pos = sorted([r[key] for r in data[name] if r["observed_label"]], reverse=True)
                neg = [r[key] for r in data[name] if not r["observed_label"]]
                print(key, "U at matched P", {n: sum(v >= pos[n-1] for v in neg) for n in (600,700,726)})
        print(name, check(data[name], summaries[name], {i:r["group_id"] for i,r in lookup.items()}))


if __name__ == "__main__":
    main()
