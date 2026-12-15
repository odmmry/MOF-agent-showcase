"""Run molSimplify descriptors in a process isolated from model inference."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cif", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    from molSimplify.Informatics.MOF.MOF_descriptors import get_MOF_descriptors
    names, _ = get_MOF_descriptors(data=str(args.cif.resolve()), depth=3,
                                   path=str(args.output.resolve()) + "/",
                                   xyz_path=str((args.output / "structure.xyz").resolve()))
    if len(names) <= 1:
        raise RuntimeError("Empty RAC descriptor output")
    (args.output / "rac_status.json").write_text(json.dumps({"status": "success", "descriptor_names": names}) + "\n")


if __name__ == "__main__":
    main()
