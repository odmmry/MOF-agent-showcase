"""Inventory a published MOF structure-quality dataset, without fitting or scoring."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile


SHA256 = "19224eb8c791bca836dbb28da92fdf09b8dde5dac7cf753d9048e0cd29a96532"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Archive does not match the inspected published version")
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        descriptors = {Path(n).stem: n for n in names if n.startswith("dataset/descriptor/") and n.endswith(".json")}
        inventories = []
        for name in names:
            if not name.startswith("dataset/label/") or not name.endswith(".csv"):
                continue
            raw = archive.read(name)
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            valid = [r for r in rows if r.get("filename", "").strip() and r.get("has_error") in {"0", "1"}]
            ids = [row["filename"] for row in valid]
            matched = sorted(set(ids) & set(descriptors))
            inventories.append({"path": name, "sha256": hashlib.sha256(raw).hexdigest(),
                                "raw_rows": len(rows), "valid_label_rows": len(valid),
                                "blank_or_footer_rows": len(rows) - len(valid), "unique_ids": len(set(ids)),
                                "valid_has_error_counts": dict(Counter(r["has_error"] for r in valid)),
                                "exact_descriptor_matches": len(matched),
                                "exact_matching_ids_sha256": hashlib.sha256("\n".join(matched).encode()).hexdigest()})
        sample_name = sorted(descriptors.values())[0]
        sample = json.loads(archive.read(sample_name))
        result = {"source": "https://zenodo.org/records/19144569", "license": "CC-BY-4.0",
                  "archive_sha256": SHA256, "descriptor_files": len(descriptors),
                  "descriptor_sample_keys": sorted(sample), "label_tables": inventories,
                  "task": "structural error / computation readiness; not experimental synthesis outcome",
                  "status": "inventory_only_no_model_selection_or_test_scoring",
                  "next_checks": ["Verify human-label provenance and paper methods",
                                  "Validate CIF representation precision against original structures",
                                  "Audit overlap with all candidate pretrained models",
                                  "Freeze family-grouped train/validation/test lists before fitting",
                                  "Exclude labels, checker scores and identifiers from input features"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"descriptor_files": result["descriptor_files"], "label_tables": inventories}))


if __name__ == "__main__":
    main()
