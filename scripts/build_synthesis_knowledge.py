"""Build condition-scoped evidence from pinned, measured ActMOF experiments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

COMMIT = "f1733f05bf8f18a585d50088b8aae3f86a2c5078"
SOURCE = "https://github.com/deep-synthesis/ActMOF/blob/" + COMMIT
CAMPAIGN_HASHES = {
    "CAU-10": "6b0fdf6199ac4df670393a6c75ca8e37ea704da87910d29fda005a3768c494a4",
    "CAU-23": "66c399099e345bc07ae1a0ffd23024f7fc333ea45421fcb30ee2fab24ce563ae",
    "MIL-160": "6b1ada165f624c8d7c77d8a4a759f004ecc09475e6407f66d494968461bfe4ab",
    "MIL-53-muc": "9b056d6f7670dcd873302a6a88b77d36119ba61ba3ee9931540cbd9973e35d79",
    "MTV-MIL-160": "302e1ba1ce81953a2af00fcaa4c56c64b00dc1d25e230bb9fbfebfafce92c00c",
    "MTV-MOF-303": "15125d63163a1c8323f8e42bde0abfd6e18d0ceb3297003f22abb1138a97418c",
}


def build_campaign_records(directory):
    records = []
    for material, expected in sorted(CAMPAIGN_HASHES.items()):
        path = directory / (material + ".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Pinned campaign hash mismatch: " + material)
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 12 or {r["record_id"] for r in rows} != {f"R{i:05d}" for i in range(1, 13)}:
            raise ValueError("Unexpected campaign records")
        for row in rows:
            if row["status"] != "completed":
                raise ValueError("Uncompleted experiment cannot supply measured evidence")
            q = float(row["q"])
            # Validation campaigns are ONE TENTH of the MOF-321 anchor scale.
            conditions = {"AlCl3_6H2O_stock_mL": int(row["metal_amount"]) / 100,
                          "NaOH_stock_mL": int(row["modulator"]) / 100,
                          "added_water_mL": int(row["add_solvent"]) / 100,
                          "hold_time_min": int(row["reaction_time"]) * 5,
                          "temperature_C": int(row["reaction_temperature"]) * 5,
                          "stock_concentration_mg_mL": 100, "linker_amount_mmol": 0.1,
                          "method": "microwave", "solvent": "DI water", "transfer_to_candidate": "not established"}
            summary = (f"{material}实测{row['record_id']}：100 mg/mL AlCl3·6H2O水溶液{conditions['AlCl3_6H2O_stock_mL']:g} mL，"
                       f"100 mg/mL NaOH水溶液{conditions['NaOH_stock_mL']:g} mL，另加水{conditions['added_water_mL']:g} mL，配体0.1 mmol；"
                       f"微波{conditions['temperature_C']} °C保持{conditions['hold_time_min']} min；报告q={q:g}。")
            records.append({"id": f"actmof.campaign.{material.lower()}.{row['record_id'].lower()}",
                            "kind": "case", "topic": "synthesis", "title": material + " 条件实验 " + row["record_id"],
                            "material_id": material, "retrieval_scope": "same_material", "metal_nodes": ["Al"],
                            "text": "作者验证实验中的条件相关PXRD观察；仅保留测量字段，不将模型预测列当实测。不同材料的q不可直接比较。完整配体身份、混合比例及后处理须查原文，未从材料名称推断。",
                            "synthesis_outcome": "unknown", "conditions_summary": summary, "synthesis_conditions": conditions,
                            "observation": {"kind": "no_product_reported" if q == 0 else "positive_crystallinity_index",
                                            "crystallinity_index_q": q, "intensity": float(row["intensity"]),
                                            "FWHM_deg": float(row["fwhm"]), "evidence_type": "measured",
                                            "label_scope": "condition_specific_PXRD", "round": int(row["round"])},
                            "source": {"type": "published_dataset", "reference": "ActMOF wet-lab validation campaign",
                                       "url": SOURCE + "/wetlab/campaigns/" + material + ".csv", "record_id": row["record_id"],
                                       "commit": COMMIT, "license": "MIT; see knowledge/sources/actmof/LICENSE"},
                            "expert_review": {"status": "draft", "reason": "公开实验数据，未经本项目专家审核"}, "active": True})
    return records


def build_records(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != "9e8425cbf565db070e2bb2e46d34ddfe0405a09eeefd7c4942691c8dd4e35c5f":
        raise ValueError("Pinned measured source hash mismatch")
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    records = []
    seen = {}
    for row in rows:
        entry = int(row["entry"])
        codes = tuple(int(row[k]) for k in ["metal_amount", "modulator", "add_solvent", "reaction_time", "reaction_temperature"])
        if row["repeat_of_entry"]:
            if seen.get(codes) != int(row["repeat_of_entry"]):
                raise ValueError("Invalid repeated condition")
            continue
        if codes in seen:
            raise ValueError("Unmarked duplicate condition")
        seen[codes] = entry
        values = [float(row[k]) for k in ["AlCl3_6H2O_stock_mL", "NaOH_stock_mL", "added_water_mL", "hold_time_min", "temperature_C"]]
        if any(abs(a - b) > 1e-9 for a, b in zip(values, [codes[0]/10, codes[1]/10, codes[2]/10, codes[3]*5, codes[4]*5])):
            raise ValueError("Synthesis code/unit mismatch")
        q = int(row["q"])
        observation = "no_product_reported" if q == 0 else "positive_crystallinity_index"
        conditions = dict(zip(["AlCl3_6H2O_stock_mL", "NaOH_stock_mL", "added_water_mL", "hold_time_min", "temperature_C"], values))
        conditions.update({"stock_concentration_mg_mL": 100, "linker_amount_mmol": 1,
                           "method": "microwave", "solvent": "DI water", "transfer_to_candidate": "not established"})
        summary = (f"MOF-321 实测条目{entry}：100 mg/mL AlCl3·6H2O水溶液{values[0]:g} mL，"
                   f"100 mg/mL NaOH水溶液{values[1]:g} mL，另加水{values[2]:g} mL，配体1 mmol；"
                   f"微波{values[4]:g} °C保持{values[3]:g} min；报告q={q}。")
        records.append({"id": f"actmof.mof321.{entry:03d}", "kind": "case", "topic": "synthesis",
                        "title": f"MOF-321 条件实验 {entry}", "material_id": "MOF-321",
                        "retrieval_scope": "same_material", "metal_nodes": ["Al"],
                        "text": "特定条件下的PXRD结晶度观察。q=0为来源报告无产物；q>0不等于相纯、产率或可复现性已确认。不能标注为任意CIF的合成成功/失败。",
                        "synthesis_outcome": "unknown", "conditions_summary": summary,
                        "synthesis_conditions": conditions,
                        "observation": {"kind": observation, "crystallinity_index_q": q,
                                        "intensity": float(row["intensity"]), "FWHM_deg": float(row["FWHM_deg"]),
                                        "evidence_type": "measured", "label_scope": "condition_specific_PXRD"},
                        "source": {"type": "published_dataset", "reference": "ActMOF measured MOF-321 anchors",
                                   "url": SOURCE + "/data/anchors_mof321.csv", "row_entry": entry, "commit": COMMIT,
                                   "original_reference": "Zheng et al., ACS Central Science 2023, 9, 2161–2170",
                                   "license": "MIT; see knowledge/sources/actmof/LICENSE"},
                        "expert_review": {"status": "draft", "reason": "公开实验数据，未经本项目专家审核"}, "active": True})
    if len(rows) != 96 or len(records) != 95:
        raise ValueError("Pinned source count mismatch")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("knowledge/sources/actmof/anchors_mof321.csv"))
    parser.add_argument("--campaigns", type=Path, help="Build the six pinned wet-lab campaigns instead of MOF-321 anchors")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records = build_campaign_records(args.campaigns) if args.campaigns else build_records(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records))
    print(json.dumps({"measured_records": len(records), "no_product_records": sum(r["observation"]["crystallinity_index_q"] == 0 for r in records),
                      "emulated_records": 0, "source_sha256": CAMPAIGN_HASHES if args.campaigns else hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
