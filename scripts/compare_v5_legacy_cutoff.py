"""Compare the legacy CLscore cutoff with the frozen V5 source-screening results."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.summarize_provider_holdout import PRIMARY, summarize


LEGACY = "original_CLscore"
LEGACY_CUTOFF = 0.75


def compare(directory):
    audit = summarize(directory)
    names = ("predictions.json", "inventory.json", "metrics.json")
    files = {name: (directory / name).read_bytes() for name in names}
    predictions, inventory, metrics = (json.loads(files[name]) for name in names)

    def cohort(row):
        return "reported" if row["observed_label"] == 1 else row["source_provider"]

    totals = {"reported": sum(row["observed_label"] == 1 for row in inventory)}
    totals.update({name: group["drawn"] for name, group in audit["providers"].items()})
    if sum(totals.values()) != len(inventory):
        raise ValueError("Cohort totals differ from the archived inventory")

    def count_selected(rows):
        selected = Counter(cohort(row) for row in rows)
        return {name: selected[name] for name in totals}

    eligible = [row for row in predictions if row["eligible"]]
    legacy = count_selected(row for row in predictions if row["scores"][LEGACY] >= LEGACY_CUTOFF)
    frozen = count_selected(row for row in eligible if row["scores"][PRIMARY] >= audit["threshold"])
    # The highest U score is observed on holdout. This boundary is descriptive only.
    max_hypothetical = max(row["scores"][PRIMARY] for row in eligible if row["observed_label"] == 0)
    strict = count_selected(row for row in eligible if row["scores"][PRIMARY] > max_hypothetical)
    return {
        "input_sha256": {name: sha256(payload).hexdigest() for name, payload in files.items()},
        "drawn": totals,
        "scored": count_selected(predictions),
        "v5_eligible": count_selected(eligible),
        "source_auc": {name: metrics["metrics"][name]["source_ROC_AUC"] for name in (LEGACY, PRIMARY)},
        "legacy": {"minimum_CLscore": LEGACY_CUTOFF, "selected": legacy},
        "frozen_v5": {"minimum_score": audit["threshold"], "selected_and_eligible": frozen},
        "posthoc_v5_zero_hypothetical": {
            "score_strictly_greater_than_max_eligible_U": max_hypothetical,
            "selected_and_eligible": strict,
            "candidate_for_deployment": False,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), indent=2, allow_nan=False))
