"""Create explicit, relocatable local configuration without contacting services."""
import json
import os
from pathlib import Path


SEEDS = ["knowledge/thermal_training_cases.jsonl", "knowledge/literature_rules.jsonl",
         "knowledge/literature_synthesis_cases.jsonl", "knowledge/actmof_measured_cases.jsonl",
         "knowledge/actmof_campaign_cases.jsonl", "knowledge/darus_fe_bdc_cases.jsonl",
         "knowledge/darus_mocof1_cases.jsonl"]


def create_config(project_root, output, synth_python=".venv/bin/python", thermal_python=".venv-thermal/bin/python",
                  synth_runtime="outputs/synth-runtime", thermal_runtime="outputs/thermal-runtime",
                  thermal_enhancement=None, structure_python=None, offline=False, response_format="json_schema", pu_reference=None,
                  distance_diagnostic=False):
    root, output = Path(project_root).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Configuration already exists; choose a new output path")
    # Resolve parent aliases (e.g. /var -> /private/var on macOS) before computing
    # a relative root; otherwise loading the config can point at /private/Users.
    output = output.resolve()
    if not root.is_dir() or any(not (root / filename).is_file() for filename in SEEDS):
        raise ValueError("Project root must be a complete checkout containing the current knowledge seeds")
    if response_format not in ("json_schema", "json_object", "text"):
        raise ValueError("Unsupported response format")
    # Preserve interpreter symlinks: dereferencing a venv executable loses its environment.
    config = {"project_root": os.path.relpath(root, output.parent),
              "synth": {"python": str(synth_python), "runtime": str(synth_runtime), "bag": 100, "graph_policy": "stable-v1"},
              "thermal": {"python": str(thermal_python), "runtime": str(thermal_runtime)},
              "knowledge_database": "outputs/knowledge.sqlite", "knowledge_seeds": SEEDS,
              "worker_timeout_seconds": 1800,
              "llm": {"mode": "off" if offline else "required", "response_format": response_format,
                      "timeout_seconds": 120, "max_completion_tokens": 4096},
              "structure_checks": {"enabled": bool(structure_python)}}
    if thermal_enhancement:
        config["thermal"]["enhancement"] = str(thermal_enhancement)
    if pu_reference:
        config["synth"]["pu_reference"] = str(pu_reference)
    if distance_diagnostic:
        if not pu_reference:
            raise ValueError("--distance-diagnostic requires --pu-reference data/models/pu_stable_v1")
        config["distance_diagnostic"] = True
    if structure_python:
        config["structure_checks"].update(python=str(structure_python), max_sites=2000, candidate_timeout_seconds=180)
    encoded = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        handle.write(encoded)
    return {"status": "created", "config": str(output), "project_root": str(root),
            "runtime_validated": False, "endpoint_contacted": False,
            "next_step": "Run mof-agent doctor with this config, then assess real CIFs; init only writes configuration"}
