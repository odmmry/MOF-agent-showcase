"""Export author-published TRAINING cases only, with DOI citations and attribution."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    train = pd.read_csv(args.data / "models/thermal/train.csv")
    source = json.loads((args.data / "json/thermal/thermal_stability.json").read_text())
    by_id = {item["CoRE_name"]: item for item in source}
    records = []
    for _, row in train.iterrows():
        item = by_id[row.CoRE_name]
        if str(item["partition"]).lower() not in {"train", "training"}:
            raise ValueError("Knowledge training partition mismatch: " + row.CoRE_name)
        doi = str(item["doi"]).strip()
        records.append({"id": "thermal." + row.CoRE_name, "kind": "case", "material_id": row.CoRE_name,
                        "title": row.CoRE_name + " 文献热稳定性记录", "topic": "thermal",
                        "text": "作者公开数据中的热分解温度记录。相似材料的温度不能当作当前候选的真值，也不能证明合成条件可迁移。",
                        "thermal_stability_C": float(row["T"]), "partition": "train",
                        "source": {"type": "published_dataset", "reference": "10.5281/zenodo.5737968",
                                   "doi": doi, "url": "https://doi.org/" + doi},
                        "expert_review": {"status": "draft", "reason": "Published author data; not reviewed by this project's experts"},
                        "synthesis_conditions": None, "failure_reasons": [], "active": True})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records))
    print(json.dumps({"training_cases": len(records), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
