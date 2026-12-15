"""Run the pinned PU-CGCNN on two provenance-tracked fixtures (CPU only)."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REVISION = "242a68b1137e1026da0f28843df5c8c25bf59ada"
PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="New output directory; existing runs are never overwritten")
    parser.add_argument("--bag", type=int, choices=range(1, 101), default=1)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    output = args.output.resolve()
    fixtures = PROJECT / "data" / "smoke"
    provenance = json.loads((fixtures / "provenance.json").read_text())
    for entry in provenance["fixtures"]:
        actual = hashlib.sha256((fixtures / entry["file"]).read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError("Fixture hash mismatch: " + entry["file"])
    output.mkdir(parents=True, exist_ok=False)
    source = output / "upstream"
    inputs = output / "inputs"
    graph = output / "graph"
    inputs.mkdir()
    graph.mkdir()
    paths = ["mofsynth/generate_crystal_graph.py", "mofsynth/predict_PU_learning.py",
             "mofsynth/cgcnn/data_PU_learning.py", "mofsynth/cgcnn/model_PU_learning.py",
             "mofsynth/atom_init.json"]
    paths += [f"mofsynth/trained_models/checkpoint_bag_{i}.pth.tar"
              for i in range(1, args.bag + 1)]
    manifest = {"upstream_repository": "https://github.com/ahian-lee/MOF_synth_prediction",
                "revision": REVISION, "bag": args.bag, "python": sys.version,
                "platform": platform.platform(), "fixtures": provenance,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "packages": {name: version(name) for name in
                             ["torch", "numpy", "pymatgen", "pandas", "scipy", "scikit-learn"]},
                "resources": {}, "commands": [], "status": "preparing",
                "scope": "pipeline smoke run, not accuracy evaluation"}
    record = output / "run.json"

    def save():
        record.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    save()
    try:
        for path in paths:
            data = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=upstream)
            manifest["resources"][path] = hashlib.sha256(data).hexdigest()
            dest = source / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        script = source / "mofsynth/generate_crystal_graph.py"
        original = script.read_text()
        # macOS spawn cannot use the upstream module's main-only globals.
        # Serial mapping preserves preprocess() and all graph hyperparameters.
        if original.count("mapper = GetIterator()") != 1:
            raise ValueError("Upstream graph generator changed; inspect serial patch")
        script.write_text(original.replace("mapper = GetIterator()", "mapper = map"))
        manifest["compatibility_patch"] = {
            "file": "mofsynth/generate_crystal_graph.py",
            "change": "mapper = GetIterator() -> mapper = map",
            "patched_sha256": hashlib.sha256(script.read_bytes()).hexdigest()}
        (inputs / "atom_init.json").write_bytes((source / "mofsynth/atom_init.json").read_bytes())
        with (inputs / "id_prop.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["crystal_id", "synthesizable"])
            for entry in provenance["fixtures"]:
                (inputs / entry["file"]).write_bytes((fixtures / entry["file"]).read_bytes())
                writer.writerow([Path(entry["file"]).stem, 0])
        commands = [
            [sys.executable, str(script), "--cifs", str(inputs), "--idprop", "id_prop.csv",
             "--n", "12", "--r", "8", "--f", str(graph)],
            [sys.executable, str(source / "mofsynth/predict_PU_learning.py"),
             "--cifs", str(inputs), "--graph", str(graph), "--modeldir",
             str(source / "mofsynth/trained_models"), "--bag", str(args.bag),
             "--workers", "0", "--disable-cuda"],
        ]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for index, command in enumerate(commands):
            item = {"argv": command, "log": f"step_{index + 1}.log"}
            manifest["commands"].append(item)
            manifest["status"] = "running"
            save()
            started = time.monotonic()
            with (output / item["log"]).open("w") as log:
                result = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=log)
            item.update(returncode=result.returncode, elapsed_seconds=time.monotonic() - started)
            save()
            if result.returncode:
                raise RuntimeError(f"Step {index + 1} failed; see {output / item['log']}")
            if index == 0 and len(list(graph.glob("*.pickle"))) != len(provenance["fixtures"]):
                raise RuntimeError("Some fixtures did not produce graphs")
        csv_path = output / f"test_results_ensemble_{args.bag}models.csv"
        with csv_path.open() as handle:
            rows = list(csv.DictReader(handle))
        expected = {Path(e["file"]).stem for e in provenance["fixtures"]}
        if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
            raise RuntimeError("Prediction coverage/ID mismatch")
        for row in rows:
            score = float(row["CLscore"])
            if not math.isfinite(score) or not 0 <= score <= 1 or int(row["bagging"]) != args.bag:
                raise RuntimeError("Invalid score or ensemble coverage")
        manifest.update(status="success", predictions=rows,
                        finished_at=datetime.now(timezone.utc).isoformat())
        save()
        print(csv_path.read_text())
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=str(exc), finished_at=datetime.now(timezone.utc).isoformat())
        save()
        raise


if __name__ == "__main__":
    main()
