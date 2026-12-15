"""Post-hoc observation agreement in already-frozen retrieval outputs, not Agent accuracy."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.conditions import NUMERIC_SCALES, TEXT_FIELDS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition_key(record):
    conditions = record["synthesis_conditions"]
    numeric = {key: float(conditions[key]) for key in set(NUMERIC_SCALES) | {"stock_concentration_mg_mL"}}
    text = {key: str(conditions[key]).strip().casefold() for key in TEXT_FIELDS}
    return record["material_id"], json.dumps(dict(numeric=numeric, text=text), sort_keys=True)


def summarize(rows, method):
    matrix = Counter((r["positive_q_observed"], r[method]) for r in rows)
    positive = sum(r["positive_q_observed"] for r in rows)
    zero = len(rows) - positive
    return dict(queries=len(rows), positive_q=positive, zero_q=zero,
        agreement=(matrix[True, True] + matrix[False, False]) / len(rows),
        positive_q_recall=matrix[True, True] / positive if positive else None,
        zero_q_recall=matrix[False, False] / zero if zero else None,
        balanced_agreement=(matrix[True, True] / positive + matrix[False, False] / zero) / 2 if positive and zero else None,
        confusion=dict(positive_correct=matrix[True, True], zero_correct=matrix[False, False], positive_as_zero=matrix[True, False], zero_as_positive=matrix[False, True]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "reports/2026-11-12/condition-retrieval/protocol.json")
    parser.add_argument("--queries", type=Path, default=ROOT / "reports/2026-11-12/condition-retrieval/queries.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    prior = json.loads(args.protocol.read_text())
    sources = [ROOT / name for name in prior["source_sha256"]]
    for path in sources:
        if sha(path) != prior["source_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError("Original measured corpus changed")
    inputs = [args.protocol, args.queries, Path(__file__).resolve(), ROOT / "mof_agent/conditions.py"] + sources
    hashes = {str(path): sha(path) for path in inputs}
    args.output.mkdir(parents=True)
    request = dict(scope=__doc__, timing="Post-hoc descriptive audit of exposed observations; not a new blind test or preregistered efficacy claim",
        inputs_sha256=hashes, target="Whether the source reports a strictly positive PXRD crystallinity index q; not purity, yield, reproducibility or structure-level synthesizability",
        methods=["First returned metadata-only case observation", "First returned condition-aware case observation", "Same-material available-case majority (ties positive)"],
        subsets=["All original row-excluded queries", "Queries whose full normalized conditions are not duplicated in this corpus"],
        no_new_retrieval_or_model_fit=True, no_production_ranking_change=True)
    (args.output / "before_analysis.json").write_text(json.dumps(request, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    records = [json.loads(line) for path in sources for line in path.read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records) or len(records) != prior["queries"]:
        raise ValueError("Original corpus identity count changed")
    positive = {}
    for record in records:
        q = record["observation"]["crystallinity_index_q"]
        if not isinstance(q, (int, float)) or not math.isfinite(q) or q < 0 or record["observation"]["label_scope"] != "condition_specific_PXRD":
            raise ValueError("Missing/invalid measured condition-specific observation")
        positive[record["id"]] = q > 0
    queries = json.loads(args.queries.read_text())
    indices = {method: {r["query_id"]: r for r in queries[method]} for method in ["baseline", "condition_aware"]}
    if any(set(index) != set(by_id) for index in indices.values()):
        raise ValueError("Frozen retrieval and measurement identities differ")
    counts = Counter(condition_key(r) for r in records)
    rows = []
    for query in records:
        cid = query["id"]
        available = [r["id"] for r in records if r["id"] != cid and r["material_id"] == query["material_id"]]
        row = dict(query_id=cid, material_id=query["material_id"], positive_q_observed=positive[cid],
                   condition_group_size=counts[condition_key(query)], same_material_majority=sum(positive[k] for k in available) / len(available) >= .5)
        for method, label in [("baseline", "metadata_first"), ("condition_aware", "condition_first")]:
            ids = indices[method][cid]["retrieved_ids"]
            if not ids or cid in ids or any(k not in available for k in ids):
                raise ValueError("Query/self/material isolation failed")
            row[label] = positive[ids[0]]
            row[label + "_case"] = ids[0]
            row[label + "_returned_positive_fraction"] = sum(positive[k] for k in ids) / len(ids)
        rows.append(row)
    methods = ["metadata_first", "condition_first", "same_material_majority"]
    summary = dict(scope=__doc__, new_blind_test=False, actual_Agent_decision_effect_proven=False,
        all_queries={method: summarize(rows, method) for method in methods},
        unique_condition_queries={method: summarize([r for r in rows if r["condition_group_size"] == 1], method) for method in methods},
        per_material={material: {method: summarize([r for r in rows if r["material_id"] == material], method) for method in methods} for material in sorted({r["material_id"] for r in rows})},
        duplicate_condition_queries=sum(r["condition_group_size"] > 1 for r in rows),
        caveats=["Only seven Al materials and already-exposed source experiments; nearest outcomes need not transfer",
                 "First-case agreement is a diagnostic proxy, not a deployed prediction or expert policy",
                 "Production deliberately shows up to two cases per observation kind; returned proportions are not success probabilities",
                 "No expert approval fabricated; production drafts and automatic grades unchanged"])
    if any(sha(path) != value for path, value in hashes.items()):
        raise RuntimeError("Audit source/input changed")
    for name, value in [("summary.json", summary), ("results.json", rows)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in ["all_queries", "unique_condition_queries", "duplicate_condition_queries", "actual_Agent_decision_effect_proven"]}))


if __name__ == "__main__":
    main()
