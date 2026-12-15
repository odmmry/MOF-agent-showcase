"""Fixed development-only weighting and calibration for the V5 source study."""
from collections import Counter, defaultdict
import numpy as np

PROVIDER_ALIASES = {"CoRE": "core2019"}


def provider_name(record):
    value = record["source_provider"]
    return PROVIDER_ALIASES.get(value, value)


def checked_records(records, split):
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Nonempty unique development identities required")
    if any(r.get("split") != split or type(r.get("observed_label")) is not int or r["observed_label"] not in {0, 1}
           or not isinstance(r.get("source_provider"), str) or not r["source_provider"].strip()
           or not isinstance(r.get("group_id"), str) or not r["group_id"].strip() for r in records):
        raise ValueError("Wrong development partition, source class, provider or group")


def balanced_provider_group_weights(records):
    """Mean-one weights, equal labels/providers/groups; only training identities."""
    checked_records(records, "train")
    providers = defaultdict(set)
    groups = defaultdict(set)
    sizes = Counter()
    for row in records:
        label, provider, group = row["observed_label"], provider_name(row), row["group_id"]
        providers[label].add(provider)
        groups[label, provider].add(group)
        sizes[label, provider, group] += 1
    if set(providers) != {0, 1}:
        raise ValueError("Both source classes required for training")
    weights = []
    for row in records:
        label, provider, group = row["observed_label"], provider_name(row), row["group_id"]
        weights.append(len(records) / (2 * len(providers[label]) * len(groups[label, provider]) * sizes[label, provider, group]))
    result = np.asarray(weights, dtype=float)
    if not np.isfinite(result).all() or not (result > 0).all() or not np.isclose(result.sum(), len(records), rtol=1e-12):
        raise ValueError("Invalid sample weights")
    return result


def provider_budget_threshold(records, scores, budget=.10):
    """Maximum conservative validation U-provider cutoffs, never holdout-derived."""
    checked_records(records, "validation")
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(records),) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not 0 < budget < 1:
        raise ValueError("Finite source scores in [0,1], matching rows, and valid budget required")
    providers = sorted({provider_name(r) for r in records if r["observed_label"] == 0})
    if not providers:
        raise ValueError("Validation U source observations required")
    report = {}
    for provider in providers:
        mask = np.array([r["observed_label"] == 0 and provider_name(r) == provider for r in records])
        subset = np.sort(values[mask])
        index = min(len(subset) - 1, int(np.floor((1 - budget) * len(subset))))
        cutoff = float(np.nextafter(subset[index], np.inf))
        report[provider] = dict(validation_U=int(mask.sum()), own_cutoff=cutoff,
                                own_selected=int((values[mask] >= cutoff).sum()))
    threshold = max(row["own_cutoff"] for row in report.values())
    for provider, row in report.items():
        mask = np.array([r["observed_label"] == 0 and provider_name(r) == provider for r in records])
        row["global_selected"] = int((values[mask] >= threshold).sum())
        row["empirical_global_fraction"] = row["global_selected"] / row["validation_U"]
        row["statistical_guarantee"] = False
        if row["empirical_global_fraction"] > budget + 1e-12:
            raise ValueError("Provider empirical validation budget exceeded")
    return threshold, report
