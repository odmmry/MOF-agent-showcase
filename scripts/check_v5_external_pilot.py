"""Independently recount a pilot and audit residual links with earlier cohorts."""

import argparse
from collections import Counter
from pathlib import Path
import json
import warnings


def check(directory, historical):
    import numpy as np
    from pymatgen.core import Composition, Structure
    from sklearn.metrics import roc_auc_score

    from scripts.benchmark_pu_provider import FROZEN, paired_bootstrap, sha

    plan = json.loads((directory / "frozen-plan.json").read_bytes())
    output = json.loads((directory / "results.json").read_bytes())
    if plan["rows"] != [{k: row[k] for k in item} for row, item in zip(output["rows"], plan["rows"])] or len(output["rows"]) != len(plan["rows"]):
        raise ValueError("Result identities or frozen inputs changed")
    config = json.loads((FROZEN / "fit_protocol_before_cache.json").read_bytes())
    cohorts = {}
    for role in ("development", "holdout"):
        manifest = historical / role / "manifest.json"
        if sha(manifest) != config[f"{role}_manifest_sha256"]:
            raise ValueError("Historical V5 manifest changed after freeze")
        cohorts[role] = json.loads(manifest.read_bytes())["records"]
    links = {}
    for role, records in cohorts.items():
        hashes = {r.get("cif_sha256") for r in records} - {None}
        groups = {r.get("chemical_group") for r in records} - {None}
        dois = {r.get("doi") for r in records} - {None}
        links[role] = {}
        for row in output["rows"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if row["observed_label"]:
                    composition = Structure.from_file(row["cif"]).composition.element_composition
                    counts = {e.symbol: n for e, n in composition.items()
                              if not e.is_metal and e.symbol not in {"H", "F", "Cl", "Br", "I"}}
                    chemistry = Composition(counts).reduced_formula
                else:
                    chemistry = row["group_id"]
            matches = [key for key, match in (
                ("normalized_bytes", row.get("normalized_sha256") in hashes or row["sha256"] in hashes),
                ("chemical_group", chemistry in groups), ("doi", row.get("doi") in dois),
            ) if match]
            if matches:
                links[role][row["id"]] = matches

    scored = [r for r in output["rows"] if r["status"] == "scored"]
    without_links = [r for r in scored if not any(r["id"] in linked for linked in links.values())]
    result = {"historical_links": links, "cohorts": {}}
    for name, rows in (("all_scored", scored), ("without_detected_history_links", without_links)):
        labels = np.array([r["observed_label"] for r in rows])
        old, v5 = (np.array([r[key] for r in rows]) for key in ("old", "v5"))
        auc = {"old": float(roc_auc_score(labels, old)), "v5": float(roc_auc_score(labels, v5))}
        if name == "all_scored" and auc != output["roc_auc"]:
            raise ValueError("Pilot AUC differs from independently assembled rows")
        groups = np.array([r["group_id"] for r in rows])
        result["cohorts"][name] = {
            "scored": dict(Counter(r["source_provider"] for r in rows)),
            "at_075": {key: dict(Counter(r["source_provider"] for r in rows if r[key] >= 0.75))
                       for key in ("old", "v5")},
            "source_auc": auc,
            "v5_minus_old_group_bootstrap": paired_bootstrap(labels, v5, {"old": old}, groups, 20261207, 2000)["old"],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.historical), indent=2, allow_nan=False))
