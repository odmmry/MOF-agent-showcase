"""Summarize the frozen V5 holdout using only the archived JSON files."""
import argparse
from collections import Counter
import json
from pathlib import Path

PRIMARY = "catboost_graph_plus_legacy"


def summarize(directory):
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    predictions = load("predictions.json")
    inventory = load("inventory.json")
    metrics = load("metrics.json")
    threshold = metrics["metrics"][PRIMARY]["threshold"]
    observed = {row["id"]: row["observed_label"] for row in inventory if row["scored"]}
    scored = {row["id"]: row["observed_label"] for row in predictions}
    if (len(inventory) != len({row["id"] for row in inventory})
            or len(scored) != len(predictions) or observed != scored):
        raise ValueError("Scored identities or source labels differ from the archived inventory")

    positive = [row["scores"][PRIMARY] for row in predictions if row["observed_label"] == 1]
    hypothetical = [row for row in predictions if row["observed_label"] == 0]
    result = {}
    for provider, totals in metrics["heldout_U_providers"].items():
        rows = [row for row in hypothetical if row["source_provider"] == provider]
        scores = [row["scores"][PRIMARY] for row in rows]
        wins = sum((p > u) + 0.5 * (p == u) for p in positive for u in scores)
        chosen = [row for row in rows if row["scores"][PRIMARY] >= threshold]
        eligible_count = sum(row["eligible"] for row in rows)
        selected_eligible = sum(row["eligible"] for row in chosen)
        if (len(rows) != totals["scored"] or
                selected_eligible / totals["drawn"] != totals["selected_and_eligible_all_drawn"] or
                eligible_count / totals["drawn"] != totals["eligible_all_drawn"]):
            raise ValueError(f"Provider counts differ from archived metrics for {provider}")
        result[provider] = dict(drawn=totals["drawn"], scored=len(rows), eligible=eligible_count,
                                above_cutoff=len(chosen), selected_and_eligible=selected_eligible,
                                source_auc_vs_all_scored_P=wins / (len(positive) * len(rows)))
    if sum(row["scored"] for row in result.values()) != len(hypothetical):
        raise ValueError("Missing provider from summary")
    return dict(positive_comparator_count=len(positive), threshold=threshold,
                preparation_status_counts=dict(Counter(r["preparation_status"] for r in inventory)),
                providers=result, failed_gates=[name for name, passed in metrics["statistical_gates"].items() if not passed])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2, allow_nan=False))
