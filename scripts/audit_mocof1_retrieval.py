"""Compare first-case PXRD observations within the published MOCOF-1 series."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mof_agent.assessment import retrieve_cases
from mof_agent.knowledge import KnowledgeSnapshot, KnowledgeStore


def label(record):
    value = record["observation"].get("fitted_target_mole_fraction")
    if value is None:
        return "missing"
    return "positive" if value > 0 else "zero"


def signature(record):
    return json.dumps(record["synthesis_conditions"], sort_keys=True, allow_nan=False)


def audit(source):
    raw = source.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    with TemporaryDirectory() as folder:
        store = KnowledgeStore(Path(folder) / "diagnostic.sqlite")
        try:
            store.import_records(records, actor="mocof1-retrieval-diagnostic")
            stored = store.snapshot().records("case")
        finally:
            store.close()
    labels = Counter()
    variants = {method: Counter() for method in ("conditions", "metadata", "always_positive")}
    signatures = {row["id"]: signature(row["record"]) for row in stored}
    for query in records:
        observed = label(query)
        if observed == "missing":
            continue
        labels[observed] += 1
        group = signatures[query["id"]]
        reference = KnowledgeSnapshot([row for row in stored if signatures[row["id"]] != group])
        candidate = {"metadata": {"material_id": "MOCOF-1"}, "thermal": {}, "structure": {"metals": ["Co"]}}
        by_metadata = retrieve_cases(candidate, reference)
        candidate["metadata"]["synthesis_conditions"] = query["synthesis_conditions"]
        by_conditions = retrieve_cases(candidate, reference)
        for method, selected in (("metadata", by_metadata), ("conditions", by_conditions)):
            predicted = label(selected[0]["record"]) if selected else "missing"
            variants[method][observed, predicted] += 1
        variants["always_positive"][observed, "positive"] += 1
    summaries = {}
    for method, counts in variants.items():
        recall = {k: counts[k, k] / v for k, v in labels.items()}
        summaries[method] = {
            "correct": sum(counts[k, k] for k in labels), "recall": recall,
            "agreement": sum(counts[k, k] for k in labels) / sum(labels.values()),
            "balanced_agreement": sum(recall.values()) / len(labels),
            "observed_by_first_case": {k: {pred: counts[k, pred] for pred in ("positive", "zero", "missing")}
                                       for k in labels},
        }
    return {
        "scope": "Descriptive within-series audit of published PXRD fits, not a synthesis classifier or external held-out test",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(records), "distinct_normalized_conditions": len(set(signatures.values())),
        "query_labels": dict(labels), "query_without_fit": len(records) - sum(labels.values()),
        "rules": "Exclude the query and all records with identical normalized conditions. Missing fits remain eligible reference cases.",
        "results": summaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.cases), ensure_ascii=False, indent=2, allow_nan=False))
