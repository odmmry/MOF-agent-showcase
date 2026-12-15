"""Restore a pinned macOS arm64 scientific worker and execute real smoke inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["synth", "thermal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, help="Prepare a new runtime from the pinned upstream Git checkout after installation")
    parser.add_argument("--enhancement", type=Path)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("These environment snapshots are macOS arm64 only; Linux synthesis is validated separately by CI")
    if args.kind != "thermal" and args.enhancement:
        parser.error("--enhancement is supported only by the thermal worker")
    root = Path(__file__).resolve().parents[1]
    prefix, runtime = args.output.resolve(), args.runtime.resolve()
    if prefix.exists():
        parser.error("Output prefix exists; use a new directory to preserve previous environments and evidence")
    prepare_runtime = not (runtime / "assets.json").is_file()
    if prepare_runtime:
        if runtime.exists() or not args.upstream or not args.upstream.is_dir():
            parser.error("A missing runtime requires --upstream and a new runtime destination; existing partial runtimes are preserved")
        if prefix == runtime or runtime in prefix.parents:
            parser.error("New runtime must not equal or contain the environment prefix")
        subprocess.run(["git", "-C", str(args.upstream.resolve()), "cat-file", "-e",
                        "242a68b1137e1026da0f28843df5c8c25bf59ada^{commit}"], check=True)
    if args.enhancement and not args.enhancement.is_dir():
        parser.error("Enhancement directory does not exist")
    uv = shutil.which("uv")
    if not uv:
        parser.error("Install uv before restoring isolated scientific environments")
    lock = root / "environments" / ("assessment-macos-arm64-py39.txt" if args.kind == "synth" else "thermal-macos-arm64-py311.txt")
    lock_hash = hashlib.sha256(lock.read_bytes()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    subprocess.run([uv, "venv", "--python", "3.9" if args.kind == "synth" else "3.11", str(prefix)], cwd=root, check=True)
    python = prefix / "bin/python"
    subprocess.run([uv, "pip", "install", "--python", str(python), "-r", str(lock), "-e", str(root)], cwd=root, check=True)
    if prepare_runtime:
        subprocess.run([str(python), str(root / ("scripts/prepare_synth.py" if args.kind == "synth" else "scripts/prepare_thermal.py")),
                        "--upstream", str(args.upstream.resolve()), "--output", str(runtime)], cwd=root, check=True)
    # Freeze the project's worker code before numerical execution, just as in assess.
    package = prefix / "program_source/mof_agent"
    package.mkdir(parents=True)
    hashes = {}
    for path in sorted((root / "mof_agent").glob("*.py")):
        data = path.read_bytes()
        (package / path.name).write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    smoke = prefix / "project-smoke"
    if args.kind == "synth":
        inputs = prefix / "parity-inputs"
        subprocess.run([str(python), str(root / "scripts/prepare_parity_fixtures.py"), "--output", str(inputs)], cwd=root, check=True)
        command = [str(python), "-m", "mof_agent.synth", "--runtime", str(runtime), "--cifs", str(inputs),
                   "--output", str(smoke), "--graph-policy", "stable-v1"]
    else:
        command = [str(python), "-m", "mof_agent.thermal", "--runtime", str(runtime), "--cifs", str(root / "data/smoke"), "--output", str(smoke)]
        if args.enhancement:
            command += ["--enhancement", str(args.enhancement.resolve())]
    subprocess.run(command, cwd=package.parent, check=True)
    predictions = json.loads((smoke / "predictions.json").read_text())
    expected = 5 if args.kind == "synth" else 2
    if len(predictions) != expected or any(p.get("status") != "success" for p in predictions):
        raise ValueError("Restored environment did not successfully evaluate every expected input")
    if args.kind == "synth":
        subprocess.run([str(python), str(root / "scripts/check_synth_fixture_results.py"), "--predictions", str(smoke / "predictions.json"),
                        "--graph-policy", "stable-v1"], cwd=root, check=True)
    if hashlib.sha256(lock.read_bytes()).hexdigest() != lock_hash:
        raise ValueError("Environment snapshot changed during installation")
    summary = {"status": "success", "kind": args.kind, "platform": platform.platform(),
               "environment_snapshot": str(lock.relative_to(root)), "snapshot_sha256": lock_hash,
               "setup_source_sha256": script_hash, "program_sha256": hashes,
               "candidate_count": expected, "all_candidates_success": True,
               "runtime_prepared_from_pinned_source": prepare_runtime,
               "runtime_manifest_sha256": hashlib.sha256((runtime / "assets.json").read_bytes()).hexdigest(),
               "strict_graph_and_numeric_parity": args.kind == "synth",
               "scope": "New isolated prefix on this host, not another physical machine or prediction accuracy"}
    (prefix / "setup_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Scientific environment restored and actual smoke inputs passed: " + str(prefix))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(type(exc).__name__ + ": setup failed; partial prefix retained for inspection", file=sys.stderr)
        sys.exit(2)
