"""Local preflight with isolated worker interpreters; never sends API requests."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def probe(kind, runtime, enhancement=None, pu_reference=None, bag=100, graph_policy="legacy"):
    versions = {}
    packages = (["numpy", "pymatgen", "mofchecker", "structuregraph_helpers", "libconeangle", "pyeqeq"] if kind == "structure_checks" else
                ["numpy", "pymatgen", "torch"] if kind == "synth" else ["numpy", "tensorflow", "molSimplify", "openbabel-wheel", "catboost"])
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    details = {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}
    if kind == "structure_checks":
        from mofchecker import MOFChecker
        from .mofcheck import REVISION
        direct = json.loads(importlib.metadata.distribution("mofchecker").read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != REVISION:
            raise ValueError("MOFChecker revision differs from validated source")
        details.update(source_revision=REVISION, numerical_checks_executed=False)
    elif kind == "synth":
        from .synth import SynthPredictor
        model = SynthPredictor(runtime, bag=bag, pu_reference=pu_reference, graph_policy=graph_policy)
        if model.pu_reference_error:
            raise ValueError("P/U reference cannot load: " + model.pu_reference_error)
        details.update(resource_hashes_verified=True, configured_bag=model.bag, graph_policy=graph_policy,
                       pu_reference_metadata_sha256=model.pu_reference.metadata_sha256 if model.pu_reference else None,
                       checkpoint_weights_loaded=False)
    else:
        from .thermal import ThermalPredictor
        from openbabel import openbabel
        import molSimplify
        model = ThermalPredictor(runtime, enhancement)
        native = Path(runtime) / "bin/network"
        if not native.is_file() or not os.access(native, os.X_OK):
            raise ValueError("Zeo++ executable missing or not executable")
        details.update(resource_hashes_verified=True, feature_count=len(model.names),
                       openbabel_version=openbabel.OBReleaseVersion(), native_executable_accessible=True,
                       native_descriptor_execution_verified=False)
    return dict(status="success", **details)


def diagnose(config_path, no_llm=False):
    from .assessment import read_config
    config = read_config(config_path)
    if no_llm:
        config["llm"] = dict(config.get("llm", {}), mode="off")
    result = {"status": "success", "checks": [], "configuration_sha256": config["configuration_sha256"],
              "scope": "Local preflight only; run assess for graph/native descriptors/predictions and live LLM verification",
              "configuration_overrides": {"llm.mode": "off"} if no_llm else {}}
    kinds = ["synth", "thermal"] + (["structure_checks"] if config.get("structure_checks", {}).get("enabled") else [])
    for kind in kinds:
        settings = config[kind]
        command = [settings["python"], "-m", "mof_agent.diagnostics", "--worker", kind]
        if settings.get("runtime"):
            command += ["--runtime", settings["runtime"]]
        for field in ["enhancement", "pu_reference"]:
            if settings.get(field):
                command.extend(["--" + field.replace("_", "-"), settings[field]])
        if kind == "synth":
            command.extend(["--bag", str(settings.get("bag", 100))])
            command.extend(["--graph-policy", settings.get("graph_policy", "legacy")])
        try:
            process = subprocess.run(command, cwd=config["project_root"], capture_output=True, text=True, timeout=180)
            # Scientific libraries may write informational lines to stdout.
            lines = [line[len("MOF_DOCTOR:"):] for line in process.stdout.splitlines() if line.startswith("MOF_DOCTOR:")]
            if not lines:
                raise ValueError("Worker could not start/import diagnostics; install project into its interpreter")
            details = json.loads(lines[-1])
            if process.returncode or details["status"] != "success":
                result["status"] = "failed"
            result["checks"].append(dict(name=kind, **details))
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            result["status"] = "failed"
            result["checks"].append({"name": kind, "status": "failed", "error": str(exc)})
    if config.get("distance_diagnostic"):
        from .distance import load_model, MODEL_SHA
        try:
            load_model(config["project_root"])
            result["checks"].append(dict(name="distance_diagnostic", status="success", sha256=MODEL_SHA))
        except (OSError, EOFError, ValueError) as exc:
            result["status"] = "failed"
            result["checks"].append(dict(name="distance_diagnostic", status="failed", error=str(exc)))
    for filename in config.get("knowledge_seeds", []):
        try:
            from .knowledge import validate_record
            path = Path(filename)
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            for row in rows:
                validate_record(row)
            result["checks"].append({"name": "knowledge_seed", "file": filename, "status": "success", "records": len(rows),
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        except (OSError, ValueError, TypeError) as exc:
            result["status"] = "failed"
            result["checks"].append({"name": "knowledge_seed", "status": "failed", "file": filename, "error": str(exc)})
    llm_mode = config.get("llm", {}).get("mode", "required")
    present = bool(os.environ.get("OPENAI_API_KEY") and (os.environ.get("OPENAI_MODEL_ID") or os.environ.get("OPENAI_MODEL")))
    llm_status = "success" if llm_mode == "off" or present else ("warning" if llm_mode == "optional" else "failed")
    result["checks"].append({"name": "llm_environment", "status": llm_status,
                              "configured_mode": llm_mode, "credentials_present": present, "endpoint_contacted": False})
    if llm_status == "failed":
        result["status"] = "failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["synth", "thermal", "structure_checks"], required=True)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--enhancement", type=Path)
    parser.add_argument("--pu-reference", type=Path)
    parser.add_argument("--bag", type=int, default=100)
    parser.add_argument("--graph-policy", choices=["legacy", "stable-v1"], default="legacy")
    args = parser.parse_args()
    try:
        result = probe(args.worker, args.runtime, args.enhancement, args.pu_reference, args.bag, args.graph_policy)
    except Exception as exc:
        result = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}
    print("MOF_DOCTOR:" + json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "success" else 2


if __name__ == "__main__":
    sys.exit(main())
