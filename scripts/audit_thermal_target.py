"""Audit the frozen empirical interval and temperature-target comparisons on saved predictions."""
import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from mof_agent.assessment import compare_temperature_target

TARGETS_C = (250, 300, 350, 400)


def coverage(rows):
    covered = sum(r["empirical_interval_C"][0] <= r["target_C"] <= r["empirical_interval_C"][1] for r in rows)
    return {"scored": len(rows), "covered": covered, "coverage": covered / len(rows) if rows else None,
            "MAE_C": mean(abs(r["target_C"] - r["selected_C"]) for r in rows) if rows else None}


def target_audit(rows, target):
    outcomes, mismatches = Counter(), Counter()
    for row in rows:
        if row["status"] != "success":
            outcomes["unavailable"] += 1
            continue
        relation = compare_temperature_target(
            {"status": "success", "uncertainty": {"empirical_interval_C": row["empirical_interval_C"]},
             "applicability_domain": {"out_of_domain": row["out_of_domain"]}}, target
        )
        if relation["domain"] != "inside":
            outcomes["outside_or_unknown"] += 1
            continue
        state = relation["relation"]
        outcomes[state] += 1
        if (state == "interval_at_or_above" and row["target_C"] < target
                or state == "interval_below" and row["target_C"] >= target):
            mismatches[state] += 1
    return {"target_C": target, "outcomes": dict(outcomes), "contradicted": dict(mismatches)}


def primary_predictions(predictions):
    rows = [r for r in predictions if r["in_primary_test"]]
    scored = [r for r in rows if r["status"] == "success"]
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Primary test needs unique identities")
    if any(type(r["out_of_domain"]) is not bool or not
           r["empirical_interval_C"][0] <= r["selected_C"] <= r["empirical_interval_C"][1] for r in scored):
        raise ValueError("Invalid domain or interval in saved prediction")
    return rows, scored


def selection_audit(predictions):
    rows, scored = primary_predictions(predictions)
    if any(not all(isfinite(row[k]) for k in ("legacy_C", "selected_C")) for row in scored) or any(
            not isfinite(row["target_C"]) for row in rows):
        raise ValueError("Decision audit requires finite predictions and measured temperatures")
    legacy_order = sorted(scored, key=lambda row: (-row["legacy_C"], row["id"]))
    fusion_order = sorted(scored, key=lambda row: (-row["selected_C"], row["id"]))
    scenarios = []
    for target in TARGETS_C:
        interval = [row for row in scored if row["empirical_interval_C"][0] >= target]
        domain_interval = [row for row in interval if not row["out_of_domain"]]
        budget = len(domain_interval)
        selected_groups = {
            "legacy_point": [row for row in scored if row["legacy_C"] >= target],
            "fusion_point": [row for row in scored if row["selected_C"] >= target],
            "fusion_lower_bound": interval,
            "fusion_domain_and_lower_bound": domain_interval,
            "legacy_top_at_equal_budget": legacy_order[:budget],
            "fusion_top_at_equal_budget": fusion_order[:budget],
        }
        measured_at_or_above = sum(row["target_C"] >= target for row in rows)
        results = {}
        for name, selected in selected_groups.items():
            within_target = sum(row["target_C"] >= target for row in selected)
            results[name] = {
                "selected": len(selected),
                "selected_measured_at_or_above": within_target,
                "selected_measured_below": len(selected) - within_target,
                "fraction_selected_of_all": len(selected) / len(rows),
                "fraction_measured_below_among_selected": (len(selected) - within_target) / len(selected) if selected else None,
                "fraction_retained_of_measured_at_or_above": within_target / measured_at_or_above if measured_at_or_above else None,
            }
        joint_ids = {row["id"] for row in domain_interval}
        matched_fusion_overlap = sum(row["id"] in joint_ids for row in fusion_order[:budget])
        scenarios.append({"target_C": target, "measured_at_or_above": measured_at_or_above,
                          "equal_budget": budget, "fusion_top_and_domain_interval_overlap": matched_fusion_overlap,
                          "results": results})
    return {"scope": "Retrospective temperature-only selection on the exposed primary CIF test; no training or threshold fitting",
            "rows": len(rows), "scored": len(scored), "missing": len(rows) - len(scored),
            "matched_budget_policy": "Same selection count as domain and interval rule; rank by point prediction then saved record ID",
            "scenarios": scenarios}


def audit(predictions):
    rows, scored = primary_predictions(predictions)
    return {
        "scope": "Post-hoc descriptive audit of previously exposed primary full-CIF thermal test outcomes",
        "rows_drawn": len(rows),
        "prediction_missing": len(rows) - len(scored),
        "intervals_by_group": {
            "all_scored": coverage(scored),
            "inside_domain": coverage([r for r in scored if not r["out_of_domain"]]),
            "outside_domain": coverage([r for r in scored if r["out_of_domain"]]),
            "with_tool_warning": coverage([r for r in scored if r["warnings"]]),
            "without_tool_warning": coverage([r for r in scored if not r["warnings"]]),
        },
        "minimum_temperature_scenarios": [target_audit(rows, value) for value in TARGETS_C],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--selection", action="store_true", help="Compare temperature-only selection at original and matched budgets")
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    predictions = json.loads(raw)
    summary = selection_audit(predictions) if args.selection else audit(predictions)
    print(json.dumps(dict(summary, input_sha256=hashlib.sha256(raw).hexdigest()),
                     indent=2, allow_nan=False))
