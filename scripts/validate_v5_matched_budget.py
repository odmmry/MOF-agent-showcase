"""Choose V5 cutoffs on development data and replay them on the archived holdout."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts.compare_v5_legacy_cutoff import LEGACY, LEGACY_CUTOFF
from scripts.summarize_provider_holdout import PRIMARY, summarize


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def cohort(row):
    return "reported" if row["observed_label"] == 1 else row["source_provider"]


def selection_counts(rows):
    counts = Counter(map(cohort, rows))
    return dict(reported=counts.pop("reported", 0), hypothetical=sum(counts.values()),
                hypothetical_by_source=dict(sorted(counts.items())))


def prepare(development_path):
    rows, fingerprint = read(development_path)
    budgets = {}
    for name, subset in (("all_scored", rows), ("common_v5_eligible", [r for r in rows if r["eligible"]])):
        hypothetical = [row for row in subset if row["observed_label"] == 0]
        budget = sum(row["scores"][LEGACY] >= LEGACY_CUTOFF for row in hypothetical)
        scores = sorted((row["scores"][PRIMARY] for row in hypothetical), reverse=True)
        if not scores or budget >= len(scores):
            raise ValueError("Development budget does not define a usable cutoff")
        # Exclude the first over-budget score and all ties at that score.
        boundary = scores[budget]
        if not math.isfinite(boundary):
            raise ValueError("Nonfinite development score")
        budgets[name] = {
            "hypothetical_budget": budget,
            "v5_score_strictly_above": boundary,
            "scored": selection_counts(subset),
            "legacy_selected": selection_counts(r for r in subset if r["scores"][LEGACY] >= LEGACY_CUTOFF),
            "v5_selected": selection_counts(r for r in subset if r["scores"][PRIMARY] > boundary),
        }
    return {
        "development_predictions_sha256": fingerprint,
        "legacy_minimum_score": LEGACY_CUTOFF,
        "calibration": "Match the legacy development-U selection count in each common evaluation population, excluding cutoff ties",
        "thresholds": budgets,
    }


def evaluate(development_path, calibration_path, holdout):
    calibration, fingerprint = read(calibration_path)
    if calibration != prepare(development_path):
        raise ValueError("Frozen calibration differs from development-only calculation")
    summarize(holdout)
    rows, predictions_hash = read(holdout / "predictions.json")
    inventory, inventory_hash = read(holdout / "inventory.json")
    development, _ = read(development_path)
    for field in ("id", "group_id"):
        if {r[field] for r in development} & {r[field] for r in rows}:
            raise ValueError(f"Scored development and holdout overlap on {field}")
    metrics, _ = read(holdout / "metrics.json")
    drawn = {name: entry["drawn"] for name, entry in metrics["heldout_U_providers"].items()}
    drawn["reported"] = sum(r["observed_label"] == 1 for r in inventory)
    results = {}
    for name, subset in (("all_scored", rows), ("common_v5_eligible", [r for r in rows if r["eligible"]])):
        boundary = calibration["thresholds"][name]["v5_score_strictly_above"]
        old = selection_counts(r for r in subset if r["scores"][LEGACY] >= LEGACY_CUTOFF)
        new = selection_counts(r for r in subset if r["scores"][PRIMARY] > boundary)
        results[name] = {
            "covered": selection_counts(subset),
            "legacy_selected": old,
            "v5_selected": new,
            "v5_selected_using_legacy_numeric_cutoff": selection_counts(
                r for r in subset if r["scores"][PRIMARY] >= LEGACY_CUTOFF
            ),
            "more_reported_without_more_hypothetical": new["reported"] > old["reported"] and new["hypothetical"] <= old["hypothetical"],
        }
    return {"calibration_sha256": fingerprint, "holdout_predictions_sha256": predictions_hash,
            "holdout_inventory_sha256": inventory_hash, "drawn": drawn,
            "previously_seen_holdout": True, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    if (args.calibration is None) != (args.holdout is None):
        parser.error("--calibration and --holdout must be used together")
    result = (prepare(args.development) if args.calibration is None
              else evaluate(args.development, args.calibration, args.holdout))
    print(json.dumps(result, indent=2, allow_nan=False))
