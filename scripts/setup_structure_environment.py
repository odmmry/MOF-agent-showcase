"""Reproduce the verified optional MOFChecker environment without global installs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request

URL = "https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-osx-arm64"
SHA256 = "c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01"


def install_macos(root, destination):
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Install uv before creating this project's macOS MOFChecker environment")
    binary = root / "outputs/tooling/micromamba-2.10.0"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Micromamba download checksum/size mismatch")
        binary.write_bytes(data)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Existing Micromamba checksum mismatch; refusing to execute")
    binary.chmod(0o755)
    env = dict(os.environ, MAMBA_ROOT_PREFIX=str(root / "outputs/mamba-root"))
    subprocess.run([str(binary), "create", "-y", "-p", str(destination), "--file",
                    str(root / "environments/structure-base-conda-osx-arm64-explicit.txt")], env=env, check=True)
    python = destination / "bin/python"
    subprocess.run([uv, "pip", "install", "--python", str(python), "-r",
                    str(root / "environments/structure-installed-macos-arm64-py39.txt"), "-e", str(root)], check=True)
    return python


def install_linux(root, destination):
    if sys.version_info[:2] != (3, 9):
        raise ValueError("Start the Linux installer with Python 3.9 to match the native dependencies")
    subprocess.run([sys.executable, "-m", "venv", str(destination)], check=True)
    python = destination / "bin/python"
    pip = [str(python), "-m", "pip"]
    subprocess.run(pip + ["install", "pip==25.2", "setuptools==80.9.0", "wheel==0.45.1", "pybind11==2.6.2"],
                   check=True)
    lock = root / "environments/structure-linux-x86_64-py39.txt"
    subprocess.run(pip + ["install", "--no-build-isolation", "-r", str(lock), str(root)], check=True)
    subprocess.run(pip + ["check"], check=True)
    return python, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New environment prefix; existing prefixes are refused")
    args = parser.parse_args()
    host = platform.system(), platform.machine()
    root = Path(__file__).resolve().parents[1]
    destination = args.output.resolve()
    if destination.exists():
        parser.error("Output prefix already exists; use a new path to retain existing evidence")
    if host == ("Darwin", "arm64"):
        python = install_macos(root, destination)
    elif host == ("Linux", "x86_64"):
        python, lock = install_linux(root, destination)
    else:
        parser.error("Available environment snapshots target macOS arm64 and Linux x86-64")
    smoke = destination / "project-smoke"
    subprocess.run([str(python), "-m", "mof_agent.mofcheck", "--cifs", str(root / "data/smoke"), "--output", str(smoke)],
                   cwd=destination if host[0] == "Linux" else root, check=True)
    if host[0] == "Linux":
        negative = root / "reports/2026-11-12/mofchecker/synthetic-negative/synthetic_overcoordinated_carbon.cif"
        negative_result = smoke / "synthetic-negative.json"
        subprocess.run([str(python), "-m", "mof_agent.mofcheck", "--single", str(negative),
                        "--output", str(negative_result)], cwd=destination, check=True)
        result = subprocess.run([str(python), "-m", "scripts.check_mofchecker_platform", "--predictions",
                                 str(smoke / "predictions.json"), "--negative", str(negative_result)],
                                cwd=root, check=True, stdout=subprocess.PIPE, text=True)
        summary = dict(json.loads(result.stdout), platform=platform.platform(),
                       environment_snapshot=str(lock.relative_to(root)),
                       snapshot_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())
        (smoke / "platform-check.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print("MOFCHECKER_LINUX_SETUP:" + json.dumps(summary, ensure_ascii=False))
    print("Environment and actual MOFChecker smoke checks succeeded: " + str(destination))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(type(exc).__name__ + ": structure environment setup failed; partial prefix retained for inspection", file=sys.stderr)
        sys.exit(2)
