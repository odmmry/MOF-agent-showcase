"""Separate development/holdout files before inference without changing frozen splits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def validate_partition(records):
    identifiers, groups = set(), {}
    for row in records:
        if row["id"] in identifiers:
            raise ValueError("Duplicate candidate identity")
        identifiers.add(row["id"])
        split = row["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown frozen split")
        if row["group_id"] in groups and groups[row["group_id"]] != split:
            raise ValueError("Connected group crosses frozen partitions")
        groups[row["group_id"]] = split
    if set(groups.values()) != {"train", "validation", "test"}:
        raise ValueError("All three frozen partitions must be present")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_path = args.data / "manifest.json"
    source = source_path.read_bytes()
    parent = json.loads(source)
    validate_partition(parent["records"])
    args.output.mkdir(parents=True, exist_ok=False)
    program = Path(__file__).read_bytes()
    (args.output / "source.py").write_bytes(program)
    summary = {}
    for role, splits in [("development", {"train", "validation"}), ("holdout", {"test"})]:
        root = args.output / role
        (root / "cifs").mkdir(parents=True)
        selected = [row for row in parent["records"] if row["split"] in splits]
        for row in selected:
            if row["status"] != "success":
                continue
            if Path(row["id"]).name != row["id"] or row["id"] in {".", ".."}:
                raise ValueError("Unsafe candidate file identity")
            destination = root / "cifs" / (row["id"] + ".cif")
            shutil.copyfile(args.data / "cifs" / (row["id"] + ".cif"), destination)
            if hashlib.sha256(destination.read_bytes()).hexdigest() != row["cif_sha256"]:
                raise ValueError("Frozen CIF changed before partition copy")
        manifest = {"task": parent["task"], "role": role, "parent_manifest_sha256": hashlib.sha256(source).hexdigest(),
                    "protocol_sha256": parent["protocol_sha256"], "program_sha256": hashlib.sha256(program).hexdigest(),
                    "records": selected, "scope": "Original frozen assignments and failures retained; no predictions or refit"}
        (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        summary[role] = {"records": len(selected), "CIFs": sum(row["status"] == "success" for row in selected),
                         "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()}
    if source_path.read_bytes() != source or Path(__file__).read_bytes() != program:
        raise RuntimeError("Source manifest or partition program changed during execution")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
