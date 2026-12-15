"""Freeze and score a new COD/ARC pilot with the existing V5 and PU-CGCNN models."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

from scripts.compare_v5_legacy_cutoff import LEGACY_CUTOFF
from scripts.validate_v5_matched_budget import selection_counts


COD = Path("outputs/cod-original-full-v1")
ARC = Path("outputs/arc-structure-audit-v1")
FIT = Path("outputs/pu-provider-v5-development-run/fit")
RUNTIME = Path("outputs/synth-runtime")
FROZEN_STRUCTURE = FIT.parent / "source/mof_agent/structure.py"
CALIBRATION = Path("reports/2026-12-07/development-budget-transfer/frozen-calibration.json")
ARC_SOURCES = ("DB0", "DB5")
U_PER_SOURCE = 48


def make_plan():
    from scripts.benchmark_pu_provider import FROZEN, load, program_sources, sha

    registry_path = FROZEN / "fit_freeze_record_before_holdout.json"
    registry = load(registry_path)["resources_sha256"]
    if any(sha(FIT / name) != expected for name, expected in registry.items()):
        raise ValueError("Archived V5 model resource changed")
    freeze, request = load(FIT / "frozen_fit.json"), load(FIT / "request.json")
    # Replay uses the captured original CIF checks. The current application added other helpers.
    if dict(program_sources(), **{"mof_agent/structure.py": sha(FROZEN_STRUCTURE)}) != request["program_sha256"]:
        raise ValueError("V5 scoring code differs from the captured fit")
    reports = [Path("reports/2026-11-21/cod-phase-admission/summary.json"),
               Path("reports/2026-11-21/cod-original-full/phase-review-queue.json"),
               ARC / "records.json", CALIBRATION]
    archived, queue, arc, calibration = map(load, reports)
    if sha(reports[1]) != archived["queue_sha256"]:
        raise ValueError("COD queue differs from its archived review")
    positives = []
    for row in queue:
        if row["cod_id"] in archived["preparation_candidates"]:
            positives.append(dict(id="cod-" + row["cod_id"], observed_label=1, source_provider="COD",
                                  group_id=row["group"], sha256=row["sha256"],
                                  cif=str(COD / "originals" / (row["cod_id"] + ".cif")), doi=row["doi"]))
    if sorted(row["id"][4:] for row in positives) != sorted(archived["preparation_candidates"]):
        raise ValueError("Unexpected number of previously reviewed COD candidates")
    seen = set()
    overlap_flags = ("prior_PU_name_or_family_hint", "whole_QMOF_name_or_family_hint", "exact_prior_source_payload",
                     "exact_prior_normalized_CIF", "coarse_chemistry_seen_before", "exact_within_archive_predecessor")
    hypotheticals = []
    for prefix in ARC_SOURCES:
        candidates = [r for r in arc if r["prefix"] == prefix and r["status"] == "success"
                      and not any(r[k] for k in overlap_flags)]
        chosen = []
        for row in sorted(candidates, key=lambda r: sha256(("cod-arc-v5-pilot/" + r["id"]).encode()).hexdigest()):
            group = row["chemical_group"]
            if group in seen:
                continue
            seen.add(group)
            chosen.append(dict(id=row["id"], observed_label=0, source_provider="ARC-" + prefix, group_id=group,
                               sha256=row["cif_sha256"], cif=str(ARC / "cifs" / (row["id"] + ".cif")),
                               member=row["member"]))
            if len(chosen) == U_PER_SOURCE:
                break
        if len(chosen) != U_PER_SOURCE:
            raise ValueError(f"Insufficient unique nonmetal-composition groups in {prefix}")
        hypotheticals.extend(chosen)
    rows = positives + hypotheticals
    historical = [load(Path("outputs/pu-raw-provider-v5") / role / "manifest.json")["records"]
                  for role in ("development", "holdout")]
    old_ids = {row["id"] for split in historical for row in split}
    old_bytes = {row.get("cif_sha256") for split in historical for row in split}
    if any(row["id"] in old_ids or row["sha256"] in old_bytes or sha(Path(row["cif"])) != row["sha256"] for row in rows):
        raise ValueError("Pilot file mismatch or exact historical overlap")
    return {
        "scope": "First scoring of these pilot identities after publication/source/exposure screening; small external-source pilot",
        "inputs_sha256": {str(path): sha(path) for path in reports + [Path(__file__), registry_path, FROZEN_STRUCTURE]},
        "thresholds": {"legacy": LEGACY_CUTOFF, "primary_v5": 0.75,
                       "sensitivity_dev_budget_v5": calibration["thresholds"]["all_scored"]["v5_score_strictly_above"],
                       "frozen_v5_domain": freeze["domain_threshold"]},
        "primary_comparison": "Both score cutoffs >= 0.75, same scored cohort; more reported and no increase in either hypothetical provider",
        "runtime_assets_sha256": request["fit_configuration"]["backbone_assets_sha256"],
        "rows": rows,
    }


def score(plan):
    import numpy as np
    from runpy import run_path
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from sklearn.metrics import roc_auc_score

    from mof_agent.pu_features import graph_from_cif
    from mof_agent.synth import SynthPredictor
    from scripts.benchmark_pu_provider import PRIMARY, load, predict_head, sha
    from scripts.benchmark_pu_raw_multisource import domain_distances

    rows, arrays = [], []
    inspect_cif = run_path(str(FROZEN_STRUCTURE))["inspect_cif"]
    predictor = SynthPredictor(RUNTIME, bag=100, graph_policy="stable-v1")
    if predictor.runtime_assets_sha256 != plan["runtime_assets_sha256"]:
        raise ValueError("Wrong frozen PU-CGCNN assets")
    feature_names = load(Path("data/models/pu_stable_v1/metadata.json"))["base_feature_names"]
    with TemporaryDirectory() as work, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for index, target in enumerate(plan["rows"], 1):
            path = Path(target["cif"])
            if sha(path) != target["sha256"]:
                raise ValueError("Pilot geometry changed after freezing plan")
            row = dict(target)
            rows.append(row)
            try:
                basic = inspect_cif(path)
                structure = Structure.from_file(path)
                normalized = Structure(structure.lattice, structure.species, structure.frac_coords,
                                       to_unit_cell=True).get_sorted_structure()
                tool = Path(work) / path.name
                tool.write_text(str(CifWriter(normalized, symprec=None)))
                graph, values, names, _ = graph_from_cif(tool, RUNTIME, target["id"], neighbor_policy="stable-v1")
                if list(names) != feature_names:
                    raise ValueError("Feature layout differs from frozen V5")
                scores, _ = predictor._score_graph(graph)
                scalar = np.asarray(scores, dtype=np.float64)
                row.update(status="scored", old=float(scalar.mean()), normalized_sha256=sha(tool),
                           basic_eligible=bool(basic["status"] == "success" and basic["ordered"]
                                               and basic["has_carbon"] and basic["metals"]
                                               and basic["has_atomic_overlap"] is False))
                arrays.append(np.r_[values, np.round([scalar.mean(), scalar.std()], 5)])
            except (ValueError, RuntimeError, OSError, TypeError, KeyError, AssertionError, IndexError) as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if index % 10 == 0 or index == len(plan["rows"]):
                print(f"External pilot {index}/{len(plan['rows'])}, scored {len(arrays)}", flush=True)
    scored = [row for row in rows if row["status"] == "scored"]
    matrix = np.asarray(arrays, dtype=float)
    models = load(FIT / "models.json")
    new = predict_head(FIT, models[PRIMARY], matrix)
    with np.load(FIT / "domain.npz", allow_pickle=False) as domain:
        distances = domain_distances(matrix, domain)
    for row, value, distance in zip(scored, new, distances):
        row.update(v5=float(value), domain_distance=float(distance),
                   eligible=bool(row["basic_eligible"] and distance <= plan["thresholds"]["frozen_v5_domain"]))
    old_selected = selection_counts(r for r in scored if r["old"] >= LEGACY_CUTOFF)
    v5_selected = selection_counts(r for r in scored if r["v5"] >= plan["thresholds"]["primary_v5"])
    labels = [r["observed_label"] for r in scored]
    return {
        "rows": rows, "drawn": selection_counts(rows), "scored": selection_counts(scored),
        "v5_eligible": selection_counts(r for r in scored if r["eligible"]),
        "roc_auc": {key: float(roc_auc_score(labels, [r[key] for r in scored])) for key in ("old", "v5")},
        "legacy_selected": old_selected, "v5_selected": v5_selected,
        "v5_improves_primary": v5_selected["reported"] > old_selected["reported"] and all(
            v5_selected["hypothetical_by_source"].get(name, 0) <= old_selected["hypothetical_by_source"].get(name, 0)
            for name in ("ARC-DB0", "ARC-DB5")),
        "common_eligible_old_selected": selection_counts(r for r in scored if r["eligible"] and r["old"] >= LEGACY_CUTOFF),
        "common_eligible_v5_selected": selection_counts(r for r in scored if r["eligible"] and r["v5"] >= plan["thresholds"]["primary_v5"]),
        "sensitivity_dev_budget_v5_selected": selection_counts(
            r for r in scored if r["v5"] > plan["thresholds"]["sensitivity_dev_budget_v5"]),
        "failure_count": dict(Counter(r["source_provider"] for r in rows if r["status"] == "failed")),
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    planned = make_plan()
    if args.results is None:
        with args.plan.open("x") as output:
            json.dump(planned, output, indent=2, allow_nan=False)
            output.write("\n")
    else:
        if planned != json.loads(args.plan.read_bytes()):
            raise ValueError("Frozen pilot plan no longer reproduces")
        rendered = json.dumps(score(planned), indent=2, allow_nan=False)
        with args.results.open("x") as output:
            output.write(rendered + "\n")
