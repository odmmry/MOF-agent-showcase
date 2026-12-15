"""Build phase-indexed, condition-specific cases from the pinned DaRUS Fe–BDC table."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

SOURCE = Path("knowledge/sources/darus-fe-bdc/Fe-terephthalateRaw.csv")
SOURCE_SHA256 = "647937b28ceddf11d7ace1bb6623d19b4f65b37e9107b1e37981f415e748ec33"
DATASET_DOI = "10.18419/DARUS-5695"
PHASE_LABELS = {
    "MIL-88B (Fe)": ("MIL-88B(Fe)",),
    "MIL-88B+MIL101 (mix phases)": ("MIL-88B(Fe)", "MIL-101(Fe)"),
    "MIL-101 (Fe)": ("MIL-101(Fe)",),
    "MIL-53 (Fe)": ("MIL-53(Fe)",),
    "MIL-53 (Fe)+MIL-68 (Fe)": ("MIL-53(Fe)", "MIL-68(Fe)"),
    "MIL-68 (Fe)": ("MIL-68(Fe)",),
}


def build_fe_bdc_records(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Pinned DaRUS Fe–BDC source hash mismatch")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(handle)]
    if [r["Vial No"] for r in rows] != [f"S-{i}" for i in range(1, 8)]:
        raise ValueError("Unexpected Fe–BDC experiment IDs")
    records = []
    for row in rows:
        reported = row["Product MOF"]
        phases = PHASE_LABELS[reported]
        phase_pure = row["phase purity"] == "yes"
        if row["phase purity"] != ("yes" if len(phases) == 1 else "no"):
            raise ValueError("Fe–BDC product list conflicts with reported phase purity")
        units = tuple(row[key] for key in ("Metal salt mass unit", "Linker mass unit", "Solvent unit",
                                          "Temperature Unit", "Reaction Time Unit"))
        if units != ("mmol", "mmol", "ml", "deg C", "day"):
            raise ValueError("Unexpected Fe–BDC units")
        experiment = row["Vial No"]
        conditions = {
            "metal_precursor": row["Metal salt name"], "metal_amount_mmol": float(row["Metal salt mass"]),
            "linker_amount_mmol": float(row["Linker mass"]), "solvent": row["Solvent"],
            "solvent_volume_mL": float(row["Solvent amaount"]), "temperature_C": float(row["Temperature"]),
            "hold_time_min": int(row["Reaction Time"]) * 24 * 60, "reaction_vessel": row["Reaction vessel"],
            "modulator": "none" if row["Modulator"] == "no" else row["Modulator"],
        }
        modulator = "无" if row["Modulator"] == "no" else f"{row['Modulator']}（{row['Modulator amount']} {row['Modulator unit']}）"
        condition_summary = (
            f"{experiment} 使用 {conditions['metal_precursor']} {conditions['metal_amount_mmol']:g} mmol，"
            f"对苯二甲酸 {conditions['linker_amount_mmol']:g} mmol，{conditions['solvent']} "
            f"{conditions['solvent_volume_mL']:g} mL，调节剂 {modulator}，"
            f"{conditions['reaction_vessel']} 中 {conditions['temperature_C']:g}°C、{row['Reaction Time']} 天。"
        )
        phase_label = "来源报告相纯" if phase_pure else "来源报告混相"
        for material in phases:
            records.append({
                "id": f"darus.fe-bdc.{experiment.lower()}.{material.split('(')[0].lower()}",
                "kind": "case", "topic": "synthesis", "retrieval_scope": "same_material",
                "title": f"{experiment} {phase_label}（{' + '.join(phases)}）",
                "text": "来源的物相判定只对应该次实验。混相含所列物相，不能作为纯相合成依据。候选 CIF 身份和结果仍待验证。",
                "material_id": material, "metal_nodes": ["Fe"], "linkers": ["BDC"],
                "conditions_summary": condition_summary, "synthesis_conditions": conditions,
                "synthesis_outcome": "unknown",
                "observation": {
                    "kind": "reported_phase_pure" if phase_pure else "reported_mixed_phases",
                    "reported_phases": list(phases), "source_product_label": reported,
                    "source_phase_pure": phase_pure, "evidence_type": "measured",
                    "label_scope": "condition_specific_PXRD_phase_assignment",
                },
                "source": {
                    "type": "published_dataset", "reference": "Neubauer et al. (2026), DaRUS V1.0, Fe–terephthalate experiment " + experiment,
                    "doi": DATASET_DOI, "url": "https://darus.uni-stuttgart.de/file.xhtml?fileId=478901&version=1.0",
                    "record_id": experiment, "article_doi": "10.1021/acs.jcim.6c00542",
                    "license": "CC BY 4.0", "source_sha256": SOURCE_SHA256,
                },
                "expert_review": {"status": "draft", "reason": "原作者物相判定，待本项目专家审核"},
            })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = build_fe_bdc_records(args.source)
    with args.output.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
