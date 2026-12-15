"""Preserve published MOCOF-1 synthesis conditions and PXRD phase-fit observations."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCE = Path("knowledge/sources/darus-mocof1")
PHASE_CSV = "phase_molar-fractions.csv"
PHASE_FACTS = "target_phase_facts.json"
PARAMS_JSON = "params_from_sciformation.json"
PHASE_TABLE_SHA256 = "f55d9542608d882eb1798a15e31ac2e983c84056b24612ba368dbaf9deda027a"
HASHES = {
    PARAMS_JSON: "a1b0498fb437e922aabcc6b3a04789fcd2975dfae87cd75754c01f5a653e5edb",
    PHASE_FACTS: "d05f66bd0e11bda143802c530162acfe7035ef40d599f0dc34005e43a7a70982",
}
PHASE_COLUMNS = ("COF-366-Co", "MOCOF-1", "amorphous")
SOURCE_COMMIT = "60a2682f224cea4965bd7f4b7c989ce2ad7b1812"
OBSERVATION_TITLES = {
    "pxrd_target_fraction_positive": "PXRD 拟合分配到目标相",
    "pxrd_target_fraction_zero": "PXRD 拟合未分配到目标相",
    "pxrd_phase_fit_missing": "未提供 PXRD 相拟合结果",
}


def quantities(row):
    solvents = [(row[f"solvent_{n}_name"], row[f"solvent_{n}_volume_uL"]) for n in (1, 2, 3)]
    solvent_names = " + ".join(name for name, amount in solvents if amount > 0)
    conditions = {
        "metal_precursor": row["aminoporphyrin_monomer_type"],
        "linker_precursor": row["aldehyde_monomer_structure"],
        "solvent": solvent_names,
        "solvent_volume_mL": sum(amount for _, amount in solvents) / 1000,
        "modulator": row["acid_name"],
        "reaction_vessel": row["vessel"], "temperature_C": row["temperature_C"],
        "hold_time_min": row["duration_h"] * 60,
    }
    quantities_umol = {
        "metal_amount_mmol": "aminoporphyrin_monomer_amount_umol", "linker_amount_mmol": "aldehyde_monomer_amount_umol",
        "water_amount_mmol": "water_amount_umol", "modulator_amount_mmol": "acid_amount_umol",
    }
    for field, original in quantities_umol.items():
        value = row[original]
        if value >= 0:
            conditions[field] = value / 1000
        elif value != -1:
            raise ValueError("Unexpected missing-quantity marker: " + original)
    amounts = {key: f"{conditions[key]:g} mmol" if key in conditions else "用量未记录" for key in quantities_umol}
    component_summary = "、".join(f"{name} {amount:g} μL" for name, amount in solvents if amount > 0)
    text = (f"公开实验记录 {conditions['metal_precursor']}（{amounts['metal_amount_mmol']}），"
            f"醛前驱体 {conditions['linker_precursor']}（{amounts['linker_amount_mmol']}），"
            f"水（{amounts['water_amount_mmol']}），{conditions['modulator']}"
            f"（{amounts['modulator_amount_mmol']}），溶剂 {component_summary}，"
            f"{conditions['reaction_vessel']} 中 {conditions['temperature_C']:g}°C、{row['duration_h']:g} h。")
    return conditions, text


def phase_observation(value):
    if value is None:
        return {"kind": "pxrd_phase_fit_missing", "evidence_type": "fit_not_available",
                "label_scope": "condition_specific"}
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid published PXRD fraction")
    return {"kind": "pxrd_target_fraction_zero" if value == 0 else "pxrd_target_fraction_positive",
            "evidence_type": "estimated_from_measured_PXRD", "label_scope": "condition_specific_PXRD_fit",
            "target_phase": "MOCOF-1", "fitted_target_mole_fraction": value}


def extract_phase_facts(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PHASE_TABLE_SHA256:
        raise ValueError("Author phase table hash mismatch")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 183 or len({r["id"] for r in rows}) != 183:
        raise ValueError("Invalid source experiment identities")
    facts = {}
    for row in rows:
        if sum(bool(row[key]) for key in PHASE_COLUMNS) not in (0, 3):
            raise ValueError("Partially available fit for " + row["id"])
        facts[row["id"]] = float(row["MOCOF-1"]) if row["MOCOF-1"] else None
    return facts


def build_mocof1_records(directory):
    for name, expected in HASHES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Pinned DaRUS MOCOF-1 source hash mismatch: " + name)
    params = json.loads((directory / PARAMS_JSON).read_bytes())
    phase = json.loads((directory / PHASE_FACTS).read_bytes())
    if len(phase) != 183 or set(params) != set(phase):
        raise ValueError("Experimental identities differ between the conditions and phase-fit tables")
    records = []
    for experiment, value in sorted(phase.items()):
        condition, summary = quantities(params[experiment])
        observation = phase_observation(value)
        title = OBSERVATION_TITLES[observation["kind"]]
        if value is not None:
            summary += f" 作者拟合的 MOCOF-1 相份额为 {value:g}。"
        records.append({
            "id": "darus.mocof1." + experiment.lower(), "kind": "case", "topic": "synthesis",
            "material_id": "MOCOF-1", "retrieval_scope": "same_material", "metal_nodes": ["Co"],
            "title": f"{experiment} {title}",
            "text": "作者由实测 PXRD 拟合相份额。零只表示该次实验的拟合未分配目标相，空白表示没有拟合结果。"
                    "残余量是未分配给参考晶相的份额。样品纯度、产率和候选 CIF 的合成性需另行验证。",
            "conditions_summary": summary, "synthesis_conditions": condition, "synthesis_outcome": "unknown",
            "observation": observation,
            "source": {
                "type": "published_dataset", "reference": f"Neubauer et al. (2026), MOCOF-1 experiment {experiment}",
                "doi": "10.18419/DARUS-5695", "article_doi": "10.1021/acs.jcim.6c00542",
                "url": "https://darus.uni-stuttgart.de/file.xhtml?fileId=478907&version=1.0",
                "phase_table_url": "https://github.com/FAIRChemistry/mof-synthesis-data-modeling/blob/"
                                   + SOURCE_COMMIT + "/scripts/pxrd_analysis/data/" + PHASE_CSV,
                "record_id": experiment, "source_hashes": {PARAMS_JSON: HASHES[PARAMS_JSON], PHASE_CSV: PHASE_TABLE_SHA256},
            },
            "expert_review": {"status": "draft", "reason": "公开条件和作者相拟合，待本项目专家核对"},
        })
    counts = Counter(r["observation"]["kind"] for r in records)
    if counts != {"pxrd_target_fraction_positive": 141, "pxrd_target_fraction_zero": 39, "pxrd_phase_fit_missing": 3}:
        raise ValueError("Unexpected fitted and missing observation counts")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--extract-phase-facts", type=Path, metavar="ORIGINAL_CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.extract_phase_facts:
        facts = extract_phase_facts(args.extract_phase_facts)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(facts, sort_keys=True, indent=2, allow_nan=False) + "\n")
    else:
        rows = build_mocof1_records(args.source)
        with args.output.open("x", encoding="utf-8") as handle:
            for item in rows:
                handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
