"""Replay the effect of rules and retrieved synthesis cases on a saved batch's priority."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from mof_agent.assessment import apply_knowledge_priority, rank_candidates
from mof_agent.thermal import EXPERIMENTAL_SAMPLING_WARNING


def pick(record, fields):
    return {key: record[key] for key in fields.split() if key in record}


def project(candidate):
    """Keep the ranking inputs without copying paths, feature vectors or case texts."""
    row = pick(candidate, "id display_name priority")
    row["structure"] = pick(candidate["structure"],
                            "status ordered has_atomic_overlap metals has_carbon warnings overlap_check")
    row["metadata_conflicts"] = bool(candidate.get("metadata_conflicts"))
    quality = candidate.get("structure_checks", {})
    row["structure_checks"] = dict(pick(quality, "status"), findings=bool(quality.get("findings")))
    row["synth"] = pick(candidate["synth"], "status CLscore warnings model_revision bag training_domain graph_policy")
    reference = candidate["synth"].get("mof_pu_reference")
    if reference is not None:
        row["synth"]["mof_pu_reference"] = pick(
            reference, "status score ranking_eligible applicability_domain metadata_sha256 model_sha256 "
            "training_manifest_sha256 validation_scope")
    row["thermal"] = pick(
        candidate["thermal"], "status thermal_stability_C warnings applicability_domain uncertainty "
        "geometry_random_policy model_revision model enhancement_provenance")
    # Priority uses the presence of warnings, except for the separately counted sampling notice.
    for tool in ("structure", "synth", "thermal"):
        if "warnings" in row[tool]:
            row[tool]["warnings"] = [
                EXPERIMENTAL_SAMPLING_WARNING if tool == "thermal" and warning == EXPERIMENTAL_SAMPLING_WARNING
                else "Tool warning present" for warning in row[tool]["warnings"]
            ]
    row["rules"] = [pick(rule, "id topic judgment") for rule in candidate.get("rules", [])]
    row["retrieved_cases"] = [
        dict(id=case["id"], record=dict(
            pick(case["record"], "topic synthesis_outcome"),
            expert_review=pick(case["record"].get("expert_review", {}), "status")),
            similarity=pick(case["similarity"], "exact_cif_hash missing_case_metals condition_comparison"))
        for case in candidate.get("retrieved_cases", [])
    ]
    return row


def replay(candidates, target, *, rules, cases):
    versions = []
    for candidate in candidates:
        version = dict(candidate)
        if not rules:
            version["rules"] = []
        if not cases:
            version["retrieved_cases"] = [case for case in candidate["retrieved_cases"]
                                          if case["record"].get("topic") != "synthesis"]
        apply_knowledge_priority(version, target)
        versions.append(version)
    return rank_candidates(versions)


def compare(before, after):
    old = {row["id"]: row["priority"] for row in before}
    new = {row["id"]: row["priority"] for row in after}
    changes = []
    for cid, first in old.items():
        second = new[cid]
        if first == second:
            continue
        changes.append({"id": cid, "rank": [first["rank"], second["rank"]],
                        "grade": [first["grade"], second["grade"]],
                        "added_issues": [issue for issue in second["issues"] if issue not in first["issues"]],
                        "removed_issues": [issue for issue in first["issues"] if issue not in second["issues"]],
                        "peer_group_changed": first["ranking_basis"]["peer_ids"] != second["ranking_basis"]["peer_ids"],
                        "score_basis_changed": any(first["ranking_basis"][key] != second["ranking_basis"][key]
                                                   for key in ("synthesis", "thermal"))})
    first_top = [row["id"] for row in before[:3] if row["priority"]["grade"] != "D"]
    second_top = [row["id"] for row in after[:3] if row["priority"]["grade"] != "D"]
    inversions = sum(new[a]["rank"] > new[b]["rank"] for a, b in combinations(old, 2))
    return {"grade_changes": sum(row["grade"][0] != row["grade"][1] for row in changes),
            "rank_changes": sum(row["rank"][0] != row["rank"][1] for row in changes),
            "issue_changes": sum(bool(row["added_issues"] or row["removed_issues"]) for row in changes),
            "pairwise_order_reversals": inversions, "top_three_before": first_top,
            "top_three_after": second_top, "changed_priorities": changes}


def audit(candidates):
    if not candidates or len({row["id"] for row in candidates}) != len(candidates):
        raise ValueError("Expected a nonempty batch with unique candidate IDs")
    targets = {row["priority"]["target_temperature_C"] for row in candidates}
    if len(targets) != 1:
        raise ValueError("Candidates have inconsistent temperature targets")
    target, = targets
    full = replay(candidates, target, rules=True, cases=True)
    if [(row["id"], row["priority"]) for row in full] != [
            (row["id"], row["priority"]) for row in candidates]:
        raise ValueError("Current policy does not reproduce the saved batch priorities")
    baseline = replay(candidates, target, rules=False, cases=False)
    rule_only = replay(candidates, target, rules=True, cases=False)
    case_only = replay(candidates, target, rules=False, cases=True)
    return {
        "candidates": len(candidates), "target_temperature_C": target,
        "candidates_with_synthesis_cases": sum(any(case["record"].get("topic") == "synthesis"
                                                   for case in row["retrieved_cases"]) for row in candidates),
        "candidates_with_approved_synthesis_cases": sum(any(
            case["record"].get("topic") == "synthesis" and
            case["record"].get("expert_review", {}).get("status") == "approved"
            for case in row["retrieved_cases"]) for row in candidates),
        "candidates_with_confirmed_rule_judgments": sum(any(
            rule["judgment"] in {"supported", "risk"} for rule in row["rules"]) for row in candidates),
        "candidates_with_confirmed_synthesis_support": sum(row["confirmed_synthesis_support"] for row in full),
        "comparisons": {"rules_over_baseline": compare(baseline, rule_only),
                        "cases_over_baseline": compare(baseline, case_only),
                        "both_over_baseline": compare(baseline, full),
                        "cases_in_presence_of_rules": compare(rule_only, full),
                        "rules_in_presence_of_cases": compare(case_only, full)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assessment", type=Path, help="Saved assessment.json or an exported ranking snapshot")
    parser.add_argument("--snapshot", type=Path, help="Export only the fields required for independent replay")
    args = parser.parse_args()
    raw = args.assessment.read_bytes()
    assessment = json.loads(raw)
    input_digest = sha256(raw).hexdigest()
    original_digest = assessment.get("source_assessment_sha256", input_digest)
    result = audit(assessment["candidates"])
    if args.snapshot:
        candidates = [project(candidate) for candidate in assessment["candidates"]]
        if audit(candidates) != result:
            raise ValueError("Export does not preserve case and rule comparisons")
        with args.snapshot.open("x") as destination:
            json.dump({"source_assessment_sha256": original_digest, "candidates": candidates},
                      destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
    print(json.dumps({"input_sha256": input_digest, "source_assessment_sha256": original_digest,
                      "full_priority_reproduced": True, "observed_outcomes_compared": False, **result},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
