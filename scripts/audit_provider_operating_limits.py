"""Measure post-hoc V5 operating limits without changing the frozen model or gates."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts.summarize_provider_holdout import PRIMARY


def load_hashed(path, expected):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen input digest mismatch: {path.name}")
    return json.loads(data)


def joined_rows(records, predictions):
    by_id = {row["id"]: row for row in records}
    expected = {row["id"] for row in records if row["status"] == "success"}
    if (len(by_id) != len(records) or expected != {row["id"] for row in predictions}
            or len(expected) != len(predictions)):
        raise ValueError("Successful manifest identities differ from scored rows")
    drawn = Counter()
    for row in records:
        label = row["observed_label"]
        if type(label) is not int or label not in {0, 1}:
            raise ValueError("Expected binary source labels")
        if label == 0 and row["source_provider"] in {"", "P", "U"}:
            raise ValueError("Expected an unambiguous U provider")
        drawn["P" if label == 1 else "U"] += 1
        if label == 0:
            drawn[row["source_provider"]] += 1
    prepared = Counter()
    scores = []
    for score in predictions:
        record = by_id[score["id"]]
        if any(record[key] != score[key] for key in ("observed_label", "source_provider", "group_id")):
            raise ValueError("Manifest and predictions disagree on identity attribution")
        p = record["observed_label"] == 1
        groups = ("P",) if p else ("U", record["source_provider"])
        prepared.update(groups)
        distance, value = score["domain_distance"], score["scores"][PRIMARY]
        if not (math.isfinite(distance) and distance >= 0 and 0 <= value <= 1
                and type(score["basic_eligible"]) is bool):
            raise ValueError("Invalid score, domain distance or eligibility")
        if score["basic_eligible"]:
            scores.append((distance, value, groups))
    return drawn, prepared, scores


def eligible_scores(rows, distance, groups):
    result = {name: [] for name in groups}
    for row_distance, score, memberships in rows:
        if row_distance <= distance:
            for name in memberships:
                result[name].append(score)
    return result


def input_attrition(drawn, scored, rows, domain):
    basic = Counter(name for _, _, memberships in rows for name in memberships)
    inside = Counter(name for distance, _, memberships in rows if distance <= domain for name in memberships)
    return {name: {"drawn": count, "not_scored": count - scored[name], "basic_gate_rejected": scored[name] - basic[name],
                   "domain_rejected_after_basic": basic[name] - inside[name], "eligible": inside[name]}
            for name, count in drawn.items()}


def minimum_budget_cutoff(eligible, caps):
    """Exclude the first disallowed observation and every tied score."""
    excess_boundaries = [sorted(eligible[group], reverse=True)[cap]
                         for group, cap in caps.items() if len(eligible[group]) > cap]
    return math.nextafter(max(excess_boundaries), math.inf) if excess_boundaries else 0.0


def operation(eligible, distance, score):
    return {"domain_cutoff": distance, "score_cutoff": score,
            "eligible": {name: len(values) for name, values in eligible.items()},
            "selected": {name: sum(value >= score for value in values) for name, values in eligible.items()}}


def operating_limits(rows, drawn, gates, frozen_distance, frozen_score):
    # Rational arithmetic preserves floor and ceiling at exact count boundaries.
    coverage = {name: math.ceil(drawn[name] * Fraction(str(gates[f"minimum_{name}_domain_coverage"])))
                for name in ("P", "U")}
    positive_min = math.ceil(drawn["P"] * Fraction(str(gates["minimum_P_selected_and_eligible_fraction"])))
    caps = {name: math.floor(total * Fraction(str(gates[
        "maximum_U_selected_and_eligible_fraction" if name == "U"
        else "each_heldout_U_provider_maximum_selected_and_eligible_fraction"])))
        for name, total in drawn.items() if name != "P"}

    frozen_eligible = eligible_scores(rows, frozen_distance, drawn)
    original = operation(frozen_eligible, frozen_distance, frozen_score)
    score_only = operation(frozen_eligible, frozen_distance, minimum_budget_cutoff(frozen_eligible, caps))
    feasible_by_domain = []
    domain_only = []
    for distance in sorted({row[0] for row in rows}):
        eligible = eligible_scores(rows, distance, drawn)
        if any(len(eligible[name]) < limit for name, limit in coverage.items()):
            continue
        by_domain = operation(eligible, distance, frozen_score)
        domain_only.append(by_domain)
        feasible_by_domain.append(operation(eligible, distance, minimum_budget_cutoff(eligible, caps)))

    def passes(result):
        return (result["selected"]["P"] >= positive_min
                and all(result["selected"][name] <= cap for name, cap in caps.items()))

    return {
        "minimum_eligible": coverage, "minimum_selected_P": positive_min, "maximum_selected_U": caps,
        "frozen": original, "score_only_max_P_within_U_budgets": score_only,
        "coverage_qualifying_domain_boundaries": len(feasible_by_domain),
        "qualifying_boundaries_with_frozen_score_cutoff": sum(map(passes, domain_only)),
        "qualifying_boundaries_with_joint_cutoffs": sum(map(passes, feasible_by_domain)),
        "lowest_coverage_qualifying_domain_at_frozen_score": domain_only[0] if domain_only else None,
        "lowest_coverage_qualifying_domain_with_joint_cutoffs": feasible_by_domain[0] if feasible_by_domain else None,
        "maximum_P_with_joint_cutoffs": max(feasible_by_domain, key=lambda row: row["selected"]["P"], default=None),
    }


def audit(root):
    studies = root / "reports/2026-11-16"
    holdout = studies / "provider-v5-holdout"
    data = studies / "provider-v5-data"
    request = studies / "provider-v5-development-fit"
    inputs_sha256 = {}

    def read(path):
        raw = path.read_bytes()
        inputs_sha256[str(path.relative_to(root))] = sha256(raw).hexdigest()
        return json.loads(raw)

    protocol_path = root / "configs/pu_raw_provider_v5.json"
    before = read(holdout / "before_predictions.json")
    data_freeze = read(data / "data_freeze_before_cache.json")
    model_path = request / "frozen_fit.json"
    protocol = read(protocol_path)
    model = read(model_path)
    if (inputs_sha256[str(protocol_path.relative_to(root))] != data_freeze["data_protocol_sha256"]
            or inputs_sha256[str(model_path.relative_to(root))] != before["fit_freeze_sha256"]):
        raise ValueError("Configuration or model settings differ from the frozen records")
    gates = protocol["deployment_gates"]
    test_manifest, dev_manifest = (load_hashed(data / f"{name}-manifest.json.gz", data_freeze["manifests_sha256"][name])
                                   for name in ("holdout", "development"))
    test_predictions = read(holdout / "predictions.json")
    inventory = read(holdout / "inventory.json")
    actual = {row["id"]: (row["observed_label"], row["preparation_status"], row["scored"]) for row in inventory}
    expected = {row["id"]: (row["observed_label"], row["status"], row["status"] == "success")
                for row in test_manifest["records"]}
    if actual != expected or len(actual) != len(inventory):
        raise ValueError("Archived outcome inventory differs from the frozen manifest")
    test_drawn, test_scored, test_rows = joined_rows(test_manifest["records"], test_predictions)
    domain, score = model["domain_threshold"], model["thresholds"][PRIMARY]
    if any(row["eligible"] != (row["basic_eligible"] and row["domain_distance"] <= domain)
           for row in test_predictions):
        raise ValueError("Frozen eligibility differs from saved predictions")
    posthoc = operating_limits(test_rows, test_drawn, gates, domain, score)
    dev = [row for row in dev_manifest["records"] if row["split"] == "validation"]
    dev_predictions = read(request / "validation_predictions.json")
    dev_drawn, dev_scored, dev_rows = joined_rows(dev, dev_predictions)
    for manifest, predictions, checks in (
            (test_manifest["records"], test_predictions, read(holdout / "basic_inputs.json")),
            (dev, dev_predictions, read(request / "validation_basic_inputs.json"))):
        checked = {row["id"]: row["basic_eligible"] for row in checks}
        if (len(checked) != len(checks) or set(checked) != {row["id"] for row in manifest}
                or any(row["basic_eligible"] != checked[row["id"]] for row in predictions)):
            raise ValueError("Archived basic checks disagree with the scored rows")
    maximum_dev_P = sum("P" in memberships for _, _, memberships in dev_rows)
    minimum_dev_P = math.ceil(dev_drawn["P"] * Fraction(str(gates["minimum_P_domain_coverage"])))
    return {
        "scope": "Exposed V5 outcomes and development availability. No fitted cutoffs, blind test or deployment decision.",
        "input_sha256": inputs_sha256, "manifest_sha256": data_freeze["manifests_sha256"],
        "holdout": {"attrition": input_attrition(test_drawn, test_scored, test_rows, domain),
                    "operating_limits": posthoc},
        "development_validation": {"attrition": input_attrition(dev_drawn, dev_scored, dev_rows, domain),
                                   "maximum_basic_eligible_P": maximum_dev_P,
                                   "P_required_at_80_percent": minimum_dev_P,
                                   "P_shortfall_before_domain": max(0, minimum_dev_P - maximum_dev_P)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(audit(args.repository), ensure_ascii=False, indent=2, allow_nan=False))
