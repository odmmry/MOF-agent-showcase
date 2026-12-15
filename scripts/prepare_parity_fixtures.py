"""Stage the exact public CIFs listed in a frozen cross-platform reference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--reference", type=Path, default=root / "data/smoke/stable_production_reference.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.reference.read_text())
    records = document["records"]
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("Duplicate reference IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    for row in records:
        source = (root / row["source_file"]).resolve()
        if root not in source.parents or source.suffix.lower() != ".cif" or source.stem != row["name"]:
            raise ValueError("Unexpected fixture path")
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["cif_sha256"]:
            raise ValueError("Public fixture differs from frozen reference")
        shutil.copyfile(source, args.output / source.name)
    print(json.dumps({"fixtures": len(records), "status": "success"}))


if __name__ == "__main__":
    main()
