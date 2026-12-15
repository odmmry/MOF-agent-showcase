"""Audit condition retrieval against a frozen row-excluded corpus; no prediction task."""
import argparse
import hashlib
import json
import statistics
import tempfile
from pathlib import Path

from mof_agent.assessment import retrieve_cases
from mof_agent.conditions import NUMERIC_SCALES, TEXT_FIELDS, validate_query_conditions
from mof_agent.knowledge import KnowledgeStore


def distance(query, record, scales):
    # Independent direct-unit metric for this fully observed, same-solvent,
    # same-concentration corpus. Not a human relevance or synthesis label.
    a, b = query["synthesis_conditions"], record["synthesis_conditions"]
    if a["stock_concentration_mg_mL"] != b["stock_concentration_mg_mL"]:
        raise ValueError("Frozen benchmark requires equal stock concentrations")
    return statistics.mean(abs(a[k] - b[k]) / scale for k, scale in scales.items())


def summarize(rows):
    materials = sorted({r["material_id"] for r in rows})
    return {"queries": len(rows), "nearest_condition_recall": statistics.mean(r["nearest_condition_found"] for r in rows),
            "mean_returned_condition_distance": statistics.mean(r["mean_returned_condition_distance"] for r in rows),
            "macro_material_mean_distance": statistics.mean(statistics.mean(r["mean_returned_condition_distance"] for r in rows if r["material_id"] == material) for material in materials),
            "irrelevant_material_cases": sum(r["irrelevant_material_cases"] for r in rows),
            "query_self_matches": sum(r["query_self_matches"] for r in rows),
            "observation_diversity_when_available": statistics.mean(r["observation_diversity_when_available"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    program_files = [Path(__file__), Path(__file__).resolve().parents[1] / "mof_agent/assessment.py",
                     Path(__file__).resolve().parents[1] / "mof_agent/conditions.py"]
    program_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in program_files}
    protocol = json.loads(args.protocol.read_text())
    if protocol["numeric_fixed_scales"] != NUMERIC_SCALES:
        raise ValueError("Condition scales differ from frozen protocol")
    records = []
    for filename, expected in protocol["source_sha256"].items():
        source = Path(filename)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen retrieval corpus changed")
        records.extend(json.loads(line) for line in source.read_text().splitlines() if line.strip())
    by_id = {r["id"]: r for r in records}
    baseline = {r["query_id"]: r for r in json.loads(args.baseline.read_text())}
    if set(baseline) != set(by_id) or len(records) != protocol["queries"]:
        raise ValueError("Baseline query identities do not match frozen corpus")
    output = {"baseline": [], "condition_aware": []}
    with tempfile.TemporaryDirectory() as temporary:
        for i, query in enumerate(records):
            available = [r for r in records if r["id"] != query["id"] and r["material_id"] == query["material_id"]]
            nearest = min(distance(query, r, protocol["numeric_fixed_scales"]) for r in available)
            available_kinds = {r["observation"]["kind"] for r in available}
            query_conditions = {k: v for k, v in query["synthesis_conditions"].items() if k in NUMERIC_SCALES or k in TEXT_FIELDS}
            validate_query_conditions(query_conditions)
            store = KnowledgeStore(Path(temporary) / f"{i}.sqlite")
            try:
                store.import_records([r for r in records if r["id"] != query["id"]], actor="retrieval-audit-only")
                candidate = {"metadata": {"material_id": query["material_id"], "synthesis_conditions": query_conditions},
                             "structure": {"metals": ["Al"]}, "thermal": {}}
                current = [r["id"] for r in retrieve_cases(candidate, store)]
            finally:
                store.close()
            for method, ids in [("baseline", baseline[query["id"]]["retrieved_ids"]), ("condition_aware", current)]:
                selected = [by_id[identifier] for identifier in ids]
                distances = [distance(query, r, protocol["numeric_fixed_scales"]) for r in selected]
                output[method].append({"query_id": query["id"], "material_id": query["material_id"],
                                       "retrieved_ids": ids, "mean_returned_condition_distance": statistics.mean(distances),
                                       "nearest_condition_found": min(distances) <= nearest + 1e-12,
                                       "nearest_available_distance": nearest,
                                       "irrelevant_material_cases": sum(r["material_id"] != query["material_id"] for r in selected),
                                       "query_self_matches": ids.count(query["id"]),
                                       "observation_diversity_when_available": {r["observation"]["kind"] for r in selected} == available_kinds})
    result = {"scope": protocol["scope"], "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
              "program_sha256": program_hashes,
              "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              "summary": {method: summarize(rows) for method, rows in output.items()},
              "caveat": "Nearest-distance recall audits a specified retrieval objective. It does not measure expert relevance, rank quality, synthesis prediction, generalization or an LLM/Agent accuracy gain."}
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != program_hashes[p.name] for p in program_files):
        raise ValueError("Benchmark program changed during execution")
    args.output.mkdir(parents=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "queries.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
