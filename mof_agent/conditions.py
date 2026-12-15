"""Unit-explicit comparisons for reported conditions, not recipe recommendations."""
import math

# Fixed physical scales, not fitted to outcomes or interpreted as tolerances.
NUMERIC_SCALES = {
    "temperature_C": 10.0, "hold_time_min": 10.0, "linker_amount_mmol": 0.1,
    "AlCl3_6H2O_stock_mL": 0.1, "NaOH_stock_mL": 0.1, "added_water_mL": 0.1,
    "stock_concentration_mg_mL": 100.0,
    "metal_amount_mmol": 0.1, "solvent_volume_mL": 1.0,
    "water_amount_mmol": 1.0, "modulator_amount_mmol": 0.1,
}
TEXT_FIELDS = {"method", "solvent", "metal_precursor", "reaction_vessel", "modulator", "linker_precursor"}
POSITIVE_FIELDS = {"hold_time_min", "linker_amount_mmol", "stock_concentration_mg_mL",
                   "metal_amount_mmol", "solvent_volume_mL"}
STOCK_VOLUMES = {"AlCl3_6H2O_stock_mL", "NaOH_stock_mL"}


def finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def validate_query_conditions(value):
    if not isinstance(value, dict) or set(value) - (set(NUMERIC_SCALES) | TEXT_FIELDS):
        raise ValueError("synthesis_conditions requires supported fields with explicit units")
    for field, item in value.items():
        if field in TEXT_FIELDS:
            if not isinstance(item, str) or not item.strip() or len(item) > 200:
                raise ValueError(field + " must be bounded nonempty text")
        elif not finite_number(item):
            raise ValueError(field + " must be finite numeric data")
        elif field == "temperature_C" and item <= -273.15:
            raise ValueError("Condition temperature must be above absolute zero")
        elif field != "temperature_C" and (item < 0 or (field in POSITIVE_FIELDS and item == 0)):
            raise ValueError("Invalid nonpositive synthesis quantity: " + field)
    return value


def case_conditions(value):
    value = value if isinstance(value, dict) else {}
    output = {k: v for k, v in value.items() if k in NUMERIC_SCALES or k in TEXT_FIELDS}
    ambiguous = set()
    for original, target, multiplier in [("reported_temperature_C", "temperature_C", 1),
                                         ("reported_duration_hours", "hold_time_min", 60)]:
        if finite_number(value.get(original)):
            converted = value[original] * multiplier
            if target in output and (not finite_number(output[target]) or abs(output[target] - converted) > 1e-9):
                ambiguous.add(target)
            else:
                output[target] = converted
    return output, ambiguous


def compare_conditions(query, reference):
    if not isinstance(query, dict) or not query:
        return None
    prior, ambiguous = case_conditions(reference)
    comparisons, deltas = {}, []
    categorical_mismatches = 0
    concentration_same = (finite_number(query.get("stock_concentration_mg_mL")) and
                          finite_number(prior.get("stock_concentration_mg_mL")) and
                          abs(query["stock_concentration_mg_mL"] - prior["stock_concentration_mg_mL"]) <= 1e-9)
    for field in sorted(set(query) & (set(NUMERIC_SCALES) | TEXT_FIELDS)):
        current, previous = query[field], prior.get(field)
        comparison = {"candidate": current, "case": previous, "status": "unknown"}
        if field in ambiguous:
            comparison["reason"] = "Conflicting case fields after unit conversion"
        elif previous is None:
            comparison["reason"] = "Case does not report this field in supported units"
        elif field in STOCK_VOLUMES and not concentration_same:
            comparison["reason"] = "Stock volumes require the same explicitly reported concentration"
        elif field in NUMERIC_SCALES and finite_number(current) and finite_number(previous):
            difference = abs(current - previous)
            delta = difference / NUMERIC_SCALES[field]
            if math.isfinite(delta) and math.isfinite(difference):
                deltas.append(delta)
                comparison.update(status="equal" if difference <= 1e-9 else "different",
                                  absolute_difference=difference, fixed_scale=NUMERIC_SCALES[field],
                                  scaled_absolute_difference=delta)
            else:
                comparison["reason"] = "Condition difference exceeds finite numeric range"
        elif field in TEXT_FIELDS and isinstance(current, str) and isinstance(previous, str):
            equal = current.strip().casefold() == previous.strip().casefold()
            categorical_mismatches += not equal
            comparison.update(status="equal" if equal else "different",
                              comparison_scope="Literal label only; chemical aliases and mixtures not resolved")
        else:
            comparison["reason"] = "Unsupported value type or units"
        comparisons[field] = comparison
    compared = [f for f, c in comparisons.items() if c["status"] != "unknown"]
    largest = max(deltas, default=0)
    mean = largest * (sum(d / largest for d in deltas) / len(deltas)) if largest else (0.0 if deltas else None)
    return {"fields": comparisons, "compared_fields": compared,
            "unknown_fields": [f for f, c in comparisons.items() if c["status"] == "unknown"],
            "different_fields": [f for f, c in comparisons.items() if c["status"] == "different"],
            "numeric_fields_compared": len(deltas), "categorical_mismatches": int(categorical_mismatches),
            "mean_fixed_scale_l1": mean,
            "coverage_fraction": len(compared) / len(comparisons) if comparisons else 0,
            "scope": "Descriptive condition distance with fixed physical scales; not synthesis probability, causal effect, expert tolerance or prescription"}
