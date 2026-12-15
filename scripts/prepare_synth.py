"""Prepare the pinned PU-CGCNN source/checkpoints without executing them."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REV = "242a68b1137e1026da0f28843df5c8c25bf59ada"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bag", type=int, default=100, choices=range(1, 101))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = ["mofsynth/generate_crystal_graph.py", "mofsynth/atom_init.json",
             "mofsynth/cgcnn/data_PU_learning.py", "mofsynth/cgcnn/model_PU_learning.py"]
    paths += [f"mofsynth/trained_models/checkpoint_bag_{i}.pth.tar" for i in range(1, args.bag + 1)]
    manifest = {"repository": "https://github.com/ahian-lee/MOF_synth_prediction",
                "revision": REV, "bag": args.bag, "resources": {}, "original_sha256": {}}
    for name in paths:
        content = subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=args.upstream)
        manifest["original_sha256"][name] = hashlib.sha256(content).hexdigest()
        if name.endswith("generate_crystal_graph.py"):
            text = content.decode()
            if text.count("mapper = GetIterator()") != 1:
                raise ValueError("Inspect graph compatibility patch: upstream changed")
            content = text.replace("mapper = GetIterator()", "mapper = map").encode()
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        manifest["resources"][name] = hashlib.sha256(content).hexdigest()
    manifest["patch"] = "Graph generation uses serial map; numerical graph parameters unchanged"
    (args.output / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
