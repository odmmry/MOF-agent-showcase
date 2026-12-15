"""Multi-candidate orchestration, evidence fusion, and transparent ranking."""
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .knowledge import KnowledgeStore, evaluate_rules
from .conditions import validate_query_conditions, compare_conditions
from .llm import explain
from .structure import basic_eligible, copy_cif, explicit_metal_symbols, inspect_cif, metadata_conflicts
from .thermal import EXPERIMENTAL_SAMPLING_WARNING


GRADE_LABELS = {"A": "有已确认依据，仍待实验验证", "B": "模型结果可比较，合成证据不足",
                "C": "存在风险或缺失信息，需优先核查", "D": "结构输入未通过基础检查"}


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def snapshot_package_sources(package, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in sorted(Path(package).glob("*.py")):
        content = path.read_bytes()
        (destination / path.name).write_bytes(content)
        hashes[path.name] = hashlib.sha256(content).hexdigest()
    return hashes


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    if not isinstance(config.get("project_root", ".."), str) or not config.get("project_root", "..").strip():
        raise ValueError("project_root must be a nonempty path string")
    timeout = config.get("worker_timeout_seconds", 1800)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
        raise ValueError("worker_timeout_seconds must be a positive integer")
    llm = config.get("llm", {})
    if not isinstance(llm, dict):
        raise ValueError("llm must be an object")
    for field, default in [("timeout_seconds", 120), ("max_completion_tokens", 4096)]:
        value = llm.get(field, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("llm." + field + " must be a positive integer")
    if llm.get("response_format", "json_schema") not in ("json_schema", "json_object", "text"):
        raise ValueError("Unsupported llm.response_format")
    seeds = config.get("knowledge_seeds", [])
    if not isinstance(seeds, list) or any(not isinstance(p, str) or not p.strip() for p in seeds):
        raise ValueError("knowledge_seeds must contain path strings")
    if not isinstance(config.get("knowledge_database"), str) or not config["knowledge_database"].strip():
        raise ValueError("knowledge_database must be a nonempty path string")
    root = (path.parent / config.get("project_root", "..")).resolve()
    for tool in ["synth", "thermal"]:
        if tool not in config or not isinstance(config[tool], dict):
            raise ValueError("Configuration requires synth and thermal workers")
        config[tool] = dict(config[tool])
        for field in ["python", "runtime", "enhancement", "pu_reference"]:
            if field in {"python", "runtime"} or field in config[tool]:
                if not isinstance(config[tool].get(field), str) or not config[tool][field].strip():
                    raise ValueError(tool + "." + field + " must be a nonempty path string")
            if config[tool].get(field):
                # Dereferencing a venv interpreter symlink launches base Python
                # and loses that environment's installed packages.
                target = root / config[tool][field]
                config[tool][field] = os.path.abspath(target) if field == "python" else str(target.resolve())
    bag = config["synth"].get("bag", 100)
    if isinstance(bag, bool) or not isinstance(bag, int) or not 1 <= bag <= 100:
        raise ValueError("synth.bag must be an integer from 1 to 100")
    if config["synth"].get("graph_policy", "legacy") not in ("legacy", "stable-v1"):
        raise ValueError("Unsupported synthesis graph_policy")
    if not isinstance(config.get("distance_diagnostic", False), bool):
        raise ValueError("distance_diagnostic must be boolean")
    if config.get("distance_diagnostic") and (not config["synth"].get("pu_reference")
                                              or config["synth"].get("graph_policy") != "stable-v1"):
        raise ValueError("Distance diagnostic requires stable-v1 with a P/U reference")
    quality = config.get("structure_checks", {})
    if not isinstance(quality, dict) or not isinstance(quality.get("enabled", False), bool):
        raise ValueError("structure_checks must be an object with boolean enabled")
    if quality.get("enabled"):
        if not isinstance(quality.get("python"), str) or not quality["python"].strip():
            raise ValueError("Enabled structure_checks requires its Python interpreter")
        quality = dict(quality, python=os.path.abspath(root / quality["python"]))
        for name, default in [("max_sites", 2000), ("candidate_timeout_seconds", 180)]:
            value = quality.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Invalid structure_checks limit: " + name)
        config["structure_checks"] = quality
    config["knowledge_database"] = str((root / config["knowledge_database"]).resolve())
    config["knowledge_seeds"] = [str((root / p).resolve()) for p in config.get("knowledge_seeds", [])]
    config["project_root"] = str(root)
    if config.get("llm", {}).get("mode", "required") not in ("required", "optional", "off"):
        raise ValueError("llm.mode must be required, optional, or off")
    config["configuration_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return config


def load_metadata(path):
    if not path:
        return {}
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"candidates"} or not isinstance(data["candidates"], list):
        raise ValueError("Metadata must contain a candidates array")
    allowed = {"path", "id", "material_id", "metal_nodes", "linkers", "topology", "origin", "notes",
               "activation_conditions", "synthesis_conditions", "thermal_variant"}
    result = {}
    for entry in data["candidates"]:
        if not isinstance(entry, dict) or set(entry) - allowed or not isinstance(entry.get("path"), str):
            raise ValueError("Unsupported candidate metadata fields")
        for name in ["metal_nodes", "linkers"]:
            if name in entry and (not isinstance(entry[name], list) or any(not isinstance(x, str) for x in entry[name])):
                raise ValueError(name + " must be an array of strings")
        for name in ["id", "material_id", "topology", "origin", "notes", "activation_conditions"]:
            if name in entry and (not isinstance(entry[name], str) or len(entry[name]) > 4000):
                raise ValueError(name + " must be bounded text")
        if "synthesis_conditions" in entry:
            validate_query_conditions(entry["synthesis_conditions"])
        if "thermal_variant" in entry:
            variant = entry["thermal_variant"]
            if (not isinstance(variant, dict) or set(variant) != {"path", "source", "description"}
                    or any(not isinstance(v, str) or not v.strip() or len(v) > 4000 for v in variant.values())):
                raise ValueError("thermal_variant requires nonempty path, source and description")
            entry["thermal_variant"] = dict(variant, path=str((path.parent / variant["path"]).resolve()))
        key = str((path.parent / entry["path"]).resolve())
        if key in result:
            raise ValueError("Duplicate metadata entry for " + key)
        result[key] = {k: v for k, v in entry.items() if k != "path"}
    return result


def discover_inputs(paths):
    results = []
    for value in paths:
        path = Path(value).resolve()
        if path.is_dir():
            children = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".cif")
            results.extend(children if children else [path])
        else:
            results.append(path)
    return list(dict.fromkeys(results))


def stop_worker(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_worker(kind, config, inputs, output, variant_inputs=None):
    settings = config[kind]
    module = "mofcheck" if kind == "structure_checks" else kind
    command = [settings["python"], "-m", "mof_agent." + module, "--cifs", str(inputs), "--output", str(output / kind)]
    if variant_inputs is not None:
        command += ["--variant-cifs", str(variant_inputs)]
    if kind != "structure_checks":
        command += ["--runtime", settings["runtime"]]
    else:
        command += ["--max-sites", str(settings.get("max_sites", 2000)),
                    "--candidate-timeout", str(settings.get("candidate_timeout_seconds", 180))]
    if kind == "synth":
        command += ["--bag", str(settings.get("bag", 100))]
        command += ["--graph-policy", settings.get("graph_policy", "legacy")]
        if settings.get("pu_reference"):
            command += ["--pu-reference", settings["pu_reference"]]
    elif settings.get("enhancement"):
        command += ["--enhancement", settings["enhancement"]]
    trace = {"tool": kind, "argv": command, "status": "failed", "log": kind + ".log"}
    manifest = Path(settings["runtime"]) / "assets.json" if settings.get("runtime") else None
    if manifest and manifest.exists():
        trace["runtime_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if kind == "synth" and settings.get("pu_reference"):
        metadata = Path(settings["pu_reference"]) / "metadata.json"
        if metadata.is_file():
            trace["pu_reference_metadata_sha256"] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    started = time.monotonic()
    process = None
    try:
        with (output / trace["log"]).open("w") as log:
            process = subprocess.Popen(command, cwd=config.get("_worker_source_root", config["project_root"]), stdout=log, stderr=log, start_new_session=True)
            try:
                returncode = process.wait(timeout=int(config.get("worker_timeout_seconds", 1800)))
            except subprocess.TimeoutExpired:
                stop_worker(process)
                # Preserve any atomic per-candidate checkpoint already written.
                returncode = process.returncode
                trace["error"] = "Model worker exceeded configured time limit; completed candidates retained where available"
        trace["returncode"] = returncode
        file = output / kind / "predictions.json"
        if not file.exists():
            raise RuntimeError("Worker did not produce predictions.json")
        data = json.loads(file.read_text())
        if not isinstance(data, list) or len({r.get("name") for r in data}) != len(data):
            raise ValueError("Invalid/duplicate worker result IDs")
        expected = {path.stem for path in inputs.glob("*.cif")}
        if variant_inputs is not None:
            expected.update(path.stem for path in variant_inputs.glob("*.cif"))
        if any(r.get("name") not in expected for r in data):
            raise ValueError("Unexpected candidate ID in model worker output")
        trace["status"] = "success" if returncode == 0 else "partial"
        return {r["name"]: r for r in data}, trace
    except Exception as exc:
        trace["error"] = f"{type(exc).__name__}: {exc}"
        return {}, trace
    finally:
        # Also clean up if validation/waiting raises after process creation.
        stop_worker(process)
        trace["elapsed_seconds"] = time.monotonic() - started


def validate_pu_reference(result):
    if not isinstance(result, dict):
        return {"status": "failed", "error": "Invalid P/U worker record"}
    if result.get("status") != "success":
        return {"status": "failed", "error": str(result.get("error", result.get("reason", "P/U prediction unavailable")))}
    try:
        for key in ["score", "raw_model_score"]:
            value = result[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid P/U reference score")
        if result.get("diagnostic_only") is not False or result.get("experimental_probability") is not False:
            raise ValueError("Diagnostic artifact or incorrect experimental probability semantics")
        if "ranking_eligible" in result and not isinstance(result["ranking_eligible"], bool):
            raise ValueError("Invalid P/U ranking eligibility")
        if result.get("input_graph_policy", "legacy") not in {"legacy", "stable-v1"}:
            raise ValueError("Unknown P/U input graph policy")
        domain = result["applicability_domain"]
        if not isinstance(domain["out_of_domain"], bool):
            raise ValueError("Invalid applicability flag")
        for key in ["distance_5nn_standardized_rms", "training_LOO95_threshold"]:
            value = domain[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid applicability distance")
        if domain["out_of_domain"] != (domain["distance_5nn_standardized_rms"] > domain["training_LOO95_threshold"]):
            raise ValueError("Inconsistent applicability flag")
        if not result.get("validation_scope") or not result.get("model_sha256") or not result.get("training_manifest_sha256"):
            raise ValueError("Missing P/U source/version provenance")
        return result
    except (KeyError, TypeError, ValueError) as exc:
        return {"status": "failed", "error": "P/U worker contract rejected: " + str(exc)}


def validate_tool_result(kind, result, cif_sha256):
    if not isinstance(result, dict):
        return {"status": "failed", "error": "Worker contract rejected: result must be an object"}
    try:
        if not isinstance(result.get("warnings", []), list) or any(not isinstance(w, str) for w in result.get("warnings", [])):
            raise ValueError("Invalid worker warning list")
        if kind == "thermal" and "geometry_random_policy" in result:
            sampling = result["geometry_random_policy"]
            if (not isinstance(sampling, dict) or not isinstance(sampling.get("experimental"), bool) or
                    (sampling.get("name"), sampling.get("experimental")) not in
                    {("platform-native", False), ("darwin-rand-v1", True)}):
                raise ValueError("Invalid or unknown thermal sampling policy")
        if result.get("status") != "success":
            return {k: v for k, v in result.items() if k not in {"CLscore", "thermal_stability_C", "legacy_thermal_stability_C",
                                                               "mof_pu_reference", "uncertainty", "model_components", "applicability_domain"}}
        if result.get("cif_sha256") != cif_sha256:
            raise ValueError("Prediction structure hash mismatch")
        key = "CLscore" if kind == "synth" else "thermal_stability_C"
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Invalid model value")
        if kind == "synth" and (not 0 <= value <= 1 or len(result["model_scores"]) != result["bag"]):
            raise ValueError("Invalid synthesis score/ensemble coverage")
        if kind == "synth":
            if result.get("graph_policy", "legacy") not in {"legacy", "stable-v1"}:
                raise ValueError("Unknown synthesis graph policy")
            if isinstance(result["bag"], bool) or not isinstance(result["bag"], int) or not 1 <= result["bag"] <= 100:
                raise ValueError("Invalid ensemble size")
            if any(not isinstance(x, (float, int)) or isinstance(x, bool) or not math.isfinite(x) or not 0 <= x <= 1 for x in result["model_scores"]):
                raise ValueError("Invalid component model score")
            if abs(sum(result["model_scores"]) / result["bag"] - value) > 1e-6:
                raise ValueError("Ensemble average does not match component scores")
        if kind == "thermal":
            count = result["feature_count"]
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or result["matched_features"] != count or result.get("imputed_features") != [] or not isinstance(result.get("features"), dict) or len(result["features"]) != count:
                raise ValueError("Incomplete thermal feature coverage")
            if value <= -273.15:
                raise ValueError("Predicted temperature below absolute zero")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in result["features"].values()):
                raise ValueError("Nonfinite thermal descriptor")
            uncertainty = result.get("uncertainty", {})
            if not isinstance(uncertainty, dict):
                raise ValueError("Invalid uncertainty record")
            interval = uncertainty.get("empirical_interval_C")
            if interval is not None:
                if not isinstance(interval, list) or len(interval) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in interval) or not interval[0] <= value <= interval[1]:
                    raise ValueError("Invalid thermal interval or prediction outside interval")
            domain = result.get("applicability_domain")
            if domain is None:
                result = {k: v for k, v in result.items() if k != "applicability_domain"}
            if domain is not None:
                if not isinstance(domain, dict) or not isinstance(domain.get("out_of_domain"), bool):
                    raise ValueError("Invalid thermal applicability domain")
                for field in ["distance", "training_leave_one_out_95pct"]:
                    x = domain.get(field)
                    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0:
                        raise ValueError("Invalid thermal domain distance")
                if domain["out_of_domain"] != (domain["distance"] > domain["training_leave_one_out_95pct"]):
                    raise ValueError("Inconsistent thermal domain flag")
        if result.get("error") or not result.get("model_revision"):
            raise ValueError("Success result includes an error or missing model version")
        if kind == "synth" and "mof_pu_reference" in result:
            reference = validate_pu_reference(result["mof_pu_reference"])
            if reference.get("status") == "success" and reference.get("ranking_eligible", True) and reference.get("input_graph_policy", "legacy") != result.get("graph_policy", "legacy"):
                reference = {"status": "failed", "error": "P/U reference cannot rank a different graph-policy pipeline"}
            if reference.get("status") == "success" and result["bag"] != 100:
                reference = {"status": "failed", "error": "MOF P/U reference requires the original 100-model ensemble"}
            result = dict(result, mof_pu_reference=reference)
        return result
    except (KeyError, TypeError, ValueError) as exc:
        return {"name": result.get("name"), "status": "failed", "error": "Worker contract rejected: " + str(exc)}


def compare_temperature_target(thermal, target_temperature_C):
    """Compare validated model output with the requested minimum temperature."""
    if thermal.get("status") != "success":
        return {"relation": "unavailable", "domain": "unknown"}
    domain_flag = (thermal.get("applicability_domain") or {}).get("out_of_domain")
    domain = {True: "outside", False: "inside", None: "unknown"}[domain_flag]
    interval = thermal.get("uncertainty", {}).get("empirical_interval_C")
    if interval is None:
        relation = "point_at_or_above" if thermal["thermal_stability_C"] >= target_temperature_C else "point_below"
    elif interval[0] >= target_temperature_C:
        relation = "interval_at_or_above"
    elif interval[1] < target_temperature_C:
        relation = "interval_below"
    else:
        relation = "interval_crosses"
    return {"relation": relation, "domain": domain}


def assign_priority(candidate, target_temperature_C=None):
    structure = candidate["structure"]
    temperature_target = (compare_temperature_target(candidate["thermal"], target_temperature_C)
                          if target_temperature_C is not None else None)
    problems = []
    invalid = structure.get("status") != "success"
    if not invalid:
        invalid = not structure["ordered"] or bool(structure["has_atomic_overlap"]) or not structure["metals"] or not structure["has_carbon"]
    if invalid:
        grade = "D"
        problems.append("CIF 无法解析、无序/重叠，或缺少 MOF 基础组成信息")
    else:
        if candidate.get("metadata_conflicts"):
            problems.append("用户元数据与结构信息冲突")
        quality = candidate.get("structure_checks", {})
        if quality.get("status") not in {None, "disabled", "success"}:
            problems.append("MOFChecker 检查未完整完成")
        if quality.get("findings"):
            problems.append("MOFChecker 提示配位或孤立分子异常，需核对")
        reference = candidate["synth"].get("mof_pu_reference")
        if reference and reference.get("status") != "success":
            problems.append("MOF P/U 参考结果缺失或失败")
        elif reference and reference.get("ranking_eligible", True) and reference.get("applicability_domain", {}).get("out_of_domain"):
            problems.append("MOF P/U 描述符处于启发式适用域之外")
        for tool in ["synth", "thermal"]:
            if candidate[tool].get("status") != "success":
                problems.append(tool + " 结果缺失或失败")
            warnings = candidate[tool].get("warnings", [])
            if tool == "thermal" and candidate[tool].get("geometry_random_policy", {}).get("experimental"):
                # Configuration caveats must not consume the one generic tool
                # warning slot and hide an additional chemistry warning.
                problems.append("热几何使用实验采样兼容配置，需核查适用范围")
                warnings = [w for w in warnings if w != EXPERIMENTAL_SAMPLING_WARNING]
            if warnings:
                problems.append(tool + " 工具报告警告")
        if structure.get("warnings"):
            problems.append("CIF 解析存在警告")
        if structure.get("overlap_check") != "completed":
            problems.append("原子重叠检查未完成")
        thermal = candidate["thermal"]
        if thermal.get("applicability_domain", {}).get("out_of_domain"):
            problems.append("热稳定性描述符处于启发式适用域之外")
        confirmed = [r for r in candidate.get("rules", []) if r["judgment"] in {"risk", "supported"}]
        if any(r["judgment"] == "risk" for r in confirmed):
            problems.append("已确认规则提示风险")
        if candidate.get("rule_conflicts"):
            problems.append("已确认规则相互冲突")
        if candidate.get("case_conflicts"):
            problems.append("同一 CIF 的历史记录存在冲突，需核对记录与实验条件")
        historical_successes = [item for item in candidate.get("retrieved_cases", [])
                                if approved_exact_success(item) and not item["similarity"].get("missing_case_metals")]
        if historical_successes and not any(relevant_exact_success(item) for item in historical_successes):
            problems.append("历史成功案例的条件与所填候选条件不同或无法完整对照")
        if any(item["record"].get("synthesis_outcome") == "failure" and item["record"].get("expert_review", {}).get("status") == "approved"
               for item in candidate.get("retrieved_cases", [])):
            problems.append("已确认的相似合成案例有失败记录，需核对条件差异")
        if temperature_target and temperature_target["relation"] in {"interval_below", "interval_crosses", "point_below"}:
            problems.append("温度预测或经验区间下界未达到用户目标，需验证")
        grade = "C" if problems else ("A" if candidate.get("confirmed_synthesis_support") else "B")
    priority = {"grade": grade, "label": GRADE_LABELS[grade], "issues": problems,
                "meaning": "Experimental review priority, not a synthesis-success classification",
                "target_temperature_C": target_temperature_C}
    if temperature_target is not None:
        priority["temperature_target"] = temperature_target
    return priority


def rank_candidates(candidates):
    # A value from one predictor is never compared directly with a value from
    # another. Pick a common scale within each grade/issue-count peer group.
    cohorts = {}
    for c in candidates:
        cohorts.setdefault((c["priority"]["grade"], len(c["priority"]["issues"])), []).append(c)
    for peers in cohorts.values():
        references = [c["synth"].get("mof_pu_reference", {}) for c in peers]
        comparable_pu = all(r.get("status") == "success" and
                            r.get("ranking_eligible", True) and
                            r.get("applicability_domain", {}).get("out_of_domain") is False
                            for r in references)
        signatures = {json.dumps([r.get("metadata_sha256"), r.get("model_sha256"),
                                  r.get("training_manifest_sha256"), r.get("validation_scope")], sort_keys=True)
                      for r in references}
        comparable_pu = comparable_pu and len(signatures) == 1
        comparable_legacy = all(c["synth"].get("status") == "success" and
                                c["synth"].get("CLscore") is not None for c in peers)
        comparable_legacy = comparable_legacy and len({(c["synth"].get("model_revision"), c["synth"].get("bag"),
                                                       c["synth"].get("training_domain"), c["synth"].get("graph_policy", "legacy")) for c in peers}) == 1
        score_basis = "stable_CLscore" if all(c["synth"].get("graph_policy") == "stable-v1" for c in peers) else "legacy_CLscore"
        basis = "mof_pu_reference" if comparable_pu else (score_basis if comparable_legacy else "none")
        comparable_thermal = all(c["thermal"].get("status") == "success" and
                                 c["thermal"].get("applicability_domain", {}).get("out_of_domain") is False and
                                 c["thermal"].get("thermal_stability_C") is not None for c in peers)
        thermal_signatures = {json.dumps([c["thermal"].get("model_revision"), c["thermal"].get("model"),
                                          c["thermal"].get("enhancement_provenance"),
                                          c["thermal"].get("geometry_random_policy", {}).get("name", "platform-native")], sort_keys=True) for c in peers}
        comparable_thermal = comparable_thermal and len(thermal_signatures) == 1
        # Lower bounds and point predictions also use different scales.
        has_intervals = [bool(c["thermal"].get("uncertainty", {}).get("empirical_interval_C")) for c in peers]
        thermal_basis = ("interval_lower_bound" if all(has_intervals) else "point_prediction") if comparable_thermal else "none"
        for c in peers:
            c["priority"]["ranking_basis"] = {
                "synthesis": basis, "thermal": thermal_basis, "peer_ids": sorted(p["id"] for p in peers),
                "reason": "Common predictor and scale within grade/issue-count peers; no mixed-model score comparison",
                "caveat": "P/U source ranking and legacy cross-domain scores do not rank proven experimental synthesizability"}

    def key(c):
        basis = c["priority"]["ranking_basis"]
        score = (c["synth"]["mof_pu_reference"]["score"] if basis["synthesis"] == "mof_pu_reference" else
                 c["synth"].get("CLscore") if basis["synthesis"] in {"legacy_CLscore", "stable_CLscore"} else None)
        thermal = c["thermal"]
        interval = thermal.get("uncertainty", {}).get("empirical_interval_C")
        temperature = (interval[0] if basis["thermal"] == "interval_lower_bound" else
                       thermal.get("thermal_stability_C") if basis["thermal"] == "point_prediction" else None)
        return (c["priority"]["grade"], len(c["priority"]["issues"]),
                -score if score is not None else math.inf,
                -temperature if temperature is not None else math.inf, c["id"])
    output = sorted(candidates, key=key)
    for index, candidate in enumerate(output, 1):
        candidate["priority"]["rank"] = index
    return output


def retrieve_cases(candidate, store, *, conflicts=None):
    retrieved = {}
    for neighbor in candidate["thermal"].get("nearest_training_cases", []):
        item = store.get("thermal." + neighbor["id"])
        if item:
            retrieved[item["id"]] = dict(item, similarity={k: v for k, v in neighbor.items() if k != "thermal_stability_C"})
    scored = []
    material_conflicts = {}
    metals = candidate["structure"].get("metals") if candidate["structure"].get("status") != "failed" else None
    observed_metals = set(metals) if metals is not None else None
    for item in store.records(kind="case"):
        record = item["record"]
        if record.get("topic") != "synthesis":
            continue
        same_material = (isinstance(candidate["metadata"].get("material_id"), str) and
                         isinstance(record.get("material_id"), str) and
                         candidate["metadata"]["material_id"].strip().casefold() == record["material_id"].strip().casefold())
        case_hash = record.get("cif_sha256")
        candidate_hash = candidate["structure"].get("cif_sha256")
        exact = bool(case_hash and candidate_hash and case_hash.lower() == candidate_hash)
        identity = "same_bytes" if exact else "different_bytes" if case_hash and candidate_hash else "not_comparable"
        # An exact file hash establishes identity without a user-supplied name.
        if record.get("retrieval_scope") == "same_material" and not same_material and not exact:
            continue
        mismatched_metals = []
        if observed_metals is not None and (same_material or exact):
            expected_metals = set(explicit_metal_symbols(record.get("metal_nodes", [])))
            mismatched_metals = sorted(expected_metals - observed_metals)
            if mismatched_metals and same_material:
                group = tuple(sorted(expected_metals))
                conflict = material_conflicts.setdefault(group, {
                    "field": "material_id", "metadata": candidate["metadata"]["material_id"],
                    "structure": sorted(observed_metals), "reference_metals": list(group),
                    "reason": "Declared material cases list explicit metals absent from the CIF",
                    "excluded_cases": 0, "example_case": {k: item[k] for k in ("id", "revision", "sha256")},
                })
                if not exact:
                    conflict["excluded_cases"] += 1
                    continue
        matched = ["material_id"] if same_material else []
        comparisons = {}
        for field in ["metal_nodes", "linkers", "topology"]:
            supplied = candidate["metadata"].get(field)
            if field == "metal_nodes":
                supplied = candidate["structure"].get("metals") or supplied
            prior = record.get(field)
            comparisons[field] = {"candidate": supplied, "case": prior,
                                   "status": "unknown" if not supplied or not prior else "different"}
            if isinstance(supplied, list) and isinstance(prior, list) and set(supplied) & set(prior):
                matched.append(field)
                comparisons[field]["status"] = "overlap"
            elif isinstance(supplied, str) and prior == supplied:
                matched.append(field)
                comparisons[field]["status"] = "equal"
        score = (10 if exact else 0) + len(matched)
        if score:
            compared_conditions = compare_conditions(candidate["metadata"].get("synthesis_conditions"), record.get("synthesis_conditions"))
            scored.append((score, item["id"], dict(item, similarity={"exact_cif_hash": exact,
                          "cif_identity": identity,
                          "missing_case_metals": mismatched_metals,
                          "matched_fields": matched, "comparisons": comparisons,
                          "condition_comparison": compared_conditions,
                          "condition_scope": case_condition_scope(compared_conditions),
                          "unmatched_or_missing_fields": [f for f in ["metal_nodes", "linkers", "topology"] if f not in matched]})))
    if conflicts is not None:
        conflicts.extend(material_conflicts.values())
    def selection_key(entry):
        conditions = entry[2]["similarity"].get("condition_comparison") or {}
        distance = conditions.get("mean_fixed_scale_l1")
        return (-entry[0], -len(conditions.get("compared_fields", [])),
                conditions.get("categorical_mismatches", 0),
                distance if distance is not None else math.inf, entry[1])
    ordered = sorted(scored, key=selection_key)
    selected = []
    condition_groups = {}
    for _, _, item in ordered:
        record = item["record"]
        if record.get("retrieval_scope") == "same_material":
            group = (record.get("material_id"), record.get("observation", {}).get("kind"))
            if condition_groups.get(group, 0) >= 2:
                continue
            condition_groups[group] = condition_groups.get(group, 0) + 1
            item["similarity"]["selection_caveat"] = "Condition-scoped examples, at most two per observation kind; condition distance is descriptive, not a causal comparison or prescription"
        selected.append(item)
        if len(selected) == 5:
            break
    # A display limit must never hide a contradictory outcome or a reviewed
    # record for the very same CIF. Preserve one representative of each
    # outcome, review and condition class even beyond the first five.
    def exact_case_group(item):
        return (item["record"].get("synthesis_outcome", "unknown"),
                item["record"].get("expert_review", {}).get("status", "draft"),
                item["similarity"]["condition_scope"], bool(item["similarity"]["missing_case_metals"]))

    represented = {exact_case_group(item)
                   for item in selected if item["similarity"]["exact_cif_hash"]}
    for _, _, item in ordered:
        if not item["similarity"]["exact_cif_hash"]:
            continue
        group = exact_case_group(item)
        if group not in represented:
            item["similarity"]["selection_reason"] = "Preserve exact-CIF outcome, review and condition coverage beyond the display limit"
            selected.append(item)
            represented.add(group)
    for item in selected:
        retrieved[item["id"]] = item
    return list(retrieved.values())


def case_condition_scope(comparison):
    if comparison is None:
        return "not_requested"
    if comparison["different_fields"]:
        return "different_fields"
    if comparison["unknown_fields"] or not comparison["compared_fields"]:
        return "incomplete_fields"
    return "match_on_provided_fields"


def approved_exact_success(item):
    record = item["record"]
    return (record.get("topic") == "synthesis" and item.get("similarity", {}).get("exact_cif_hash") is True
            and record.get("synthesis_outcome") == "success"
            and record.get("expert_review", {}).get("status") == "approved")


def relevant_exact_success(item):
    if not approved_exact_success(item) or item["similarity"].get("missing_case_metals"):
        return False
    return case_condition_scope(item["similarity"].get("condition_comparison")) in {
        "not_requested", "match_on_provided_fields"
    }


def apply_knowledge_priority(candidate, target_temperature_C):
    """Recompute knowledge conflicts and priority from the candidate's current evidence."""
    exact_cases = [c for c in candidate["retrieved_cases"] if c["similarity"].get("exact_cif_hash")]
    outcomes = {c["record"].get("synthesis_outcome") for c in exact_cases}
    candidate["case_conflicts"] = ["success/failure outcomes for the same CIF; check conditions"] if {"success", "failure"} <= outcomes else []
    if any(c["similarity"].get("missing_case_metals") for c in exact_cases):
        candidate["case_conflicts"].append("Exact-CIF historical case lists metals absent from the parsed CIF")
    candidate["rule_conflicts"] = [topic for topic in ["synthesis", "thermal", "structure"]
                                   if {r["judgment"] for r in candidate["rules"] if r["topic"] == topic} >= {"risk", "supported"}]
    candidate["confirmed_synthesis_support"] = (
        any(r["topic"] == "synthesis" and r["judgment"] == "supported" for r in candidate["rules"]) or
        any(relevant_exact_success(item) for item in candidate["retrieved_cases"])
    ) and not candidate["case_conflicts"] and "synthesis" not in candidate["rule_conflicts"]
    candidate["priority"] = assign_priority(candidate, target_temperature_C)


def evidence_for(candidate, store):
    cid = candidate["id"]
    facts = [
        {"id": "structure:" + cid, "kind": "tool", "data": candidate["structure"],
         "supports": ["structure"] if candidate["structure"].get("status") == "success" else []},
        {"id": "metadata:" + cid, "kind": "input", "data": candidate["metadata"],
         "conflicts": candidate["metadata_conflicts"], "supports": [],
         "validation_scope": "Explicit metal symbols check for contradictions with the CIF. Absence of contradictions does not verify the material claim, complex nodes, linkers, topology or proposed conditions."},
        {"id": "synth:" + cid, "kind": "tool",
         "data": {k: v for k, v in candidate["synth"].items() if k not in {"model_scores", "graph_command"}}, "supports": []},
        {"id": "thermal:" + cid, "kind": "tool",
         "data": {k: v for k, v in candidate["thermal"].items() if k not in {"features", "rac_command", "nearest_training_cases"}},
         "supports": ["thermal"] if candidate["thermal"].get("status") == "success" else []},
        {"id": "gap:" + cid, "kind": "limitation", "data": {
            "synthesis_conditions": "See individual cited cases; transfer to candidate not established",
            "raw_material_availability": "not established",
            "expert_confirmed_synthesis_support": candidate.get("confirmed_synthesis_support", False),
            "note": "模型与相似温度案例不能确定实验配方、原料可获得性或真实合成成功率"}, "supports": []}]
    quality = candidate.get("structure_checks", {})
    if quality.get("status") not in {None, "disabled"}:
        facts.append({"id": "structure-quality:" + cid, "kind": "tool", "data": quality,
                      "source": quality.get("source", {}),
                      "supports": ["structure"] if quality.get("status") == "success" else []})
    for item in candidate["retrieved_cases"]:
        record = item["record"]
        confirmed = relevant_exact_success(item)
        facts.append({"id": f"case:{item['id']}:{item['revision']}", "kind": "case", "data": record,
                      "revision": item["revision"], "sha256": item["sha256"], "similarity": item["similarity"],
                      "source": record["source"], "supports": ["synthesis"] if confirmed else []})
    for rule in candidate["rules"]:
        facts.append({"id": f"rule:{rule['id']}:{rule['revision']}", "kind": "rule", "data": rule,
                      "source": rule["source"],
                      "supports": [rule["topic"]] if rule["judgment"] == "supported" else []})
    if candidate["metadata_conflicts"] or candidate["rule_conflicts"] or candidate["case_conflicts"]:
        facts.append({"id": "conflict:" + cid, "kind": "conflict", "supports": [],
                      "data": {"metadata": candidate["metadata_conflicts"], "rules": candidate["rule_conflicts"],
                               "cases": candidate["case_conflicts"]}})
    return facts


def stage_thermal_variant(candidate, declaration, output, directory):
    primary = candidate["structure"]
    result = {key: declaration[key] for key in ("source", "description")}
    result.update(original_cif_sha256=primary.get("cif_sha256"), input_snapshot={"status": "unavailable"},
                  structure={"status": "not_run"}, prediction={"status": "not_run"})
    if candidate["input_snapshot"]["status"] != "staged":
        result["prediction"]["reason"] = "Original CIF did not pass basic input checks"
        return result
    name = candidate["id"] + "-variant.cif"
    rejected = output / "rejected_thermal_variant_inputs" / name
    try:
        digest = copy_cif(Path(declaration["path"]), rejected)
        result["input_snapshot"] = {"status": "rejected", "file": rejected.relative_to(output).as_posix()}
        result["structure"] = {"status": "failed", "cif_sha256": digest}
        structure = inspect_cif(rejected)
        result["structure"] = structure
        if not basic_eligible(structure) or structure["has_atomic_overlap"] is not False:
            raise ValueError("Variant CIF did not complete or pass basic structure checks")
        if structure["metals"] != primary["metals"]:
            raise ValueError("Variant CIF metal elements differ from the original")
        directory.mkdir(exist_ok=True)
        staged = directory / name
        rejected.replace(staged)
        result["input_snapshot"] = {"status": "staged", "file": staged.relative_to(output).as_posix()}
    except (ValueError, OSError) as exc:
        result["prediction"]["reason"] = str(exc)
        if result["input_snapshot"]["status"] == "unavailable":
            rejected.unlink(missing_ok=True)
    return result


def assess_candidates(inputs, config_path, output, metadata_path=None, no_llm=False, target_temperature_C=None):
    from .bundle import create_bundle_manifest
    from .report import write_report
    config = read_config(config_path)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    if no_llm:
        config["llm"] = dict(config.get("llm", {}), mode="off")
    if target_temperature_C is not None and (not math.isfinite(target_temperature_C) or target_temperature_C <= -273.15):
        raise ValueError("Target temperature must be finite and above absolute zero")
    metadata = load_metadata(metadata_path)
    paths = discover_inputs(inputs)
    if not paths:
        raise ValueError("No candidate inputs")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    raw, staged = output / "tools", output / "inputs"
    variant_inputs = output / "thermal_variant_inputs"
    raw.mkdir()
    staged.mkdir()
    source_directory = output / "program_source" / "mof_agent"
    source_hashes = snapshot_package_sources(Path(__file__).parent, source_directory)
    config["_worker_source_root"] = str(source_directory.parent)
    store = KnowledgeStore(config["knowledge_database"])
    if not store.has_records():
        seeds = []
        for path in config["knowledge_seeds"]:
            seeds.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
        store.import_records(seeds, actor="project-seed-import", only_if_empty=True)
    candidates = []
    rejected = output / "rejected_inputs"
    for index, path in enumerate(paths, 1):
        cid = f"c{index:04d}"
        meta = dict(metadata.get(str(path), {}))
        variant_declaration = meta.pop("thermal_variant", None)
        candidate = {"id": cid, "display_name": meta.get("id", path.stem), "input_path": str(path),
                     "metadata": meta, "structure": {"status": "failed"}, "input_snapshot": {"status": "unavailable"},
                     "synth": {"status": "not_run", "reason": "Input checks not passed"},
                     "structure_checks": {"status": "not_run" if config.get("structure_checks", {}).get("enabled") else "disabled"},
                     "thermal": {"status": "not_run", "reason": "Input checks not passed"}}
        staged_path = staged / (cid + ".cif")
        original_path = rejected / staged_path.name
        try:
            digest = copy_cif(path, original_path)
            candidate["input_snapshot"] = {"status": "rejected", "file": f"rejected_inputs/{cid}.cif"}
            candidate["structure"]["cif_sha256"] = digest
            candidate["structure"] = inspect_cif(original_path)
            if basic_eligible(candidate["structure"]):
                original_path.replace(staged_path)
                candidate["input_snapshot"] = {"status": "staged", "file": f"inputs/{cid}.cif"}
        except Exception as exc:
            candidate["structure"].update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if candidate["input_snapshot"]["status"] == "unavailable":
                original_path.unlink(missing_ok=True)
        candidate["metadata_conflicts"] = metadata_conflicts(meta, candidate["structure"])
        if variant_declaration is not None:
            candidate["thermal_variant"] = stage_thermal_variant(candidate, variant_declaration, output, variant_inputs)
        candidates.append(candidate)
    traces = []
    if list(staged.glob("*.cif")):
        kinds = ["synth", "thermal"] + (["structure_checks"] if config.get("structure_checks", {}).get("enabled") else [])
        with ThreadPoolExecutor(max_workers=len(kinds)) as executor:
            futures = {}
            for kind in kinds:
                options = {"variant_inputs": variant_inputs} if kind == "thermal" and variant_inputs.is_dir() else {}
                futures[kind] = executor.submit(run_worker, kind, config, staged, raw, **options)
            for kind, future in futures.items():
                results, trace = future.result()
                traces.append(trace)
                for candidate in candidates:
                    if (staged / (candidate["id"] + ".cif")).exists():
                        raw_result = results.get(candidate["id"], {"status": "failed", "error": trace.get("error", "Missing candidate output")})
                        if kind == "structure_checks":
                            from .mofcheck import validate_result
                            candidate[kind] = validate_result(raw_result, candidate["structure"].get("cif_sha256"))
                        else:
                            candidate[kind] = validate_tool_result(kind, raw_result, candidate["structure"].get("cif_sha256"))
                    variant = candidate.get("thermal_variant")
                    if kind == "thermal" and variant and variant["input_snapshot"]["status"] == "staged":
                        variant_id = candidate["id"] + "-variant"
                        variant_result = results.get(variant_id, {
                            "status": "failed", "error": trace.get("error", "Missing variant thermal output")})
                        digest = variant["structure"]["cif_sha256"]
                        if "cif_sha256" in variant_result and variant_result["cif_sha256"] != digest:
                            variant_result = {"status": "failed", "error": "Thermal variant structure hash mismatch"}
                        variant["prediction"] = validate_tool_result("thermal", variant_result, digest)
    knowledge = store.snapshot()
    store.close()
    for candidate in candidates:
        if target_temperature_C is not None and "thermal_variant" in candidate:
            variant = candidate["thermal_variant"]
            variant["temperature_target"] = compare_temperature_target(variant["prediction"], target_temperature_C)
        candidate["retrieved_cases"] = retrieve_cases(candidate, knowledge, conflicts=candidate["metadata_conflicts"])
        candidate["rules"] = evaluate_rules(knowledge, candidate)
        apply_knowledge_priority(candidate, target_temperature_C)
        candidate["evidence"] = evidence_for(candidate, knowledge)
    candidates = rank_candidates(candidates)
    for candidate in candidates:
        if candidate["priority"]["grade"] == "D":
            candidate["llm"] = {"status": "not_run", "reason": "Invalid/unsupported structure input"}
        else:
            candidate["llm"] = explain(candidate, candidate["evidence"], config.get("llm", {}))
    # Research output is added after grading, ranking and LLM explanation.
    if config.get("distance_diagnostic"):
        from .distance import annotate
        annotate(candidates, config["project_root"], raw)
    failed = [c["id"] for c in candidates if c["priority"]["grade"] == "D" or
              c.get("distance_diagnostic", {}).get("status") == "failed" or
              c["synth"].get("status") != "success" or c["thermal"].get("status") != "success" or
              ("thermal_variant" in c and c["thermal_variant"]["prediction"]["status"] != "success") or
              (config["synth"].get("pu_reference") and c["synth"].get("mof_pu_reference", {}).get("status") != "success") or
              (config.get("structure_checks", {}).get("enabled") and c["structure_checks"].get("status") != "success") or
              (config.get("llm", {}).get("mode", "required") == "required" and c["llm"]["status"] != "success")]
    any_model_output = any(c[tool].get("status") == "success" for c in candidates for tool in ["synth", "thermal"])
    any_model_output = any_model_output or any(c.get("thermal_variant", {}).get("prediction", {}).get("status") == "success"
                                               for c in candidates)
    failed_tools = [trace["tool"] for trace in traces if trace.get("status") != "success"]
    result = {"schema_version": "1.0", "created_at": datetime.now(timezone.utc).isoformat(),
              "started_at": started_at, "elapsed_seconds": time.monotonic() - started,
              "status": "success" if not failed and not failed_tools else ("partial" if any_model_output else "failed"),
              "failed_candidates": failed, "failed_tools": failed_tools, "configuration_sha256": config["configuration_sha256"],
              "knowledge_snapshot": knowledge.provenance,
              "staged_candidate_ids": [path.stem for path in sorted(staged.glob("*.cif"))],
              "llm_mode": config.get("llm", {}).get("mode", "required"), "tool_trace": traces,
              "program_sha256": source_hashes, "program_source_directory": "program_source/mof_agent",
              "source_capture": "Captured before worker launch; numerical workers execute the captured package",
              "ranking_policy": "Grade A/B/C/D, fewer issues; one common synthesis model per peer group (all applicable same-artifact P/U, else common legacy, else abstain); common applicable thermal model lower bound (all intervals) or point for all; stable ID",
              "limitations": ["CLscore is not calibrated experimental success probability",
                              "Nearest material cases do not establish candidate synthesis conditions",
                              "Draft expert rules are advisory and do not drive priority",
                              "LLM references/schema are validated, not every chemical claim independently verified"],
              "candidates": candidates}
    write_json(output / "assessment.json", result)
    write_report(output / "report.md", result)
    write_json(output / "knowledge_index.json", knowledge.index)
    create_bundle_manifest(output, result)
    return result
