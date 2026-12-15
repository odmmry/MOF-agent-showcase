"""Optional pinned MOFChecker heuristics, isolated for each CIF."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings

REVISION = "077aa888f78eec374426baefac88378c23503082"
CHECKS = ["has_carbon", "has_metal", "has_hydrogen", "has_atomic_overlaps", "has_overcoordinated_c",
          "has_overcoordinated_n", "has_overcoordinated_h", "has_undercoordinated_c", "has_undercoordinated_n",
          "has_lone_molecule", "has_3d_connected_graph"]
FLAG_NAMES = {"has_atomic_overlaps": "共价半径规则提示原子接近/重叠", "has_overcoordinated_c": "碳可能过配位",
              "has_overcoordinated_n": "氮可能过配位", "has_overcoordinated_h": "氢可能过配位",
              "has_undercoordinated_c": "碳可能欠配位或缺氢", "has_undercoordinated_n": "氮可能欠配位或缺氢",
              "has_lone_molecule": "检测到孤立原子或分子，需核对客体/溶剂"}


def findings(checks):
    return [label for key, label in FLAG_NAMES.items() if checks.get(key, {}).get("value") is True]


def validate_result(record, cif_sha256):
    if not isinstance(record, dict) or record.get("cif_sha256") != cif_sha256:
        return {"status": "failed", "error": "MOFChecker result/input hash mismatch"}
    checks = record.get("checks", {})
    if not isinstance(checks, dict) or any(k not in CHECKS or not isinstance(v, dict) or v.get("status") not in {"success", "failed"} or
                                         (v.get("status") == "success" and not isinstance(v.get("value"), bool)) for k, v in checks.items()):
        return {"status": "failed", "error": "Malformed MOFChecker check coverage"}
    if record.get("status") != "success":
        return dict(record, findings=findings(checks))
    if (record.get("source_revision") != REVISION or not record.get("version") or set(checks) != set(CHECKS) or
            any(not isinstance(v, dict) or v.get("status") != "success" or not isinstance(v.get("value"), bool) for v in checks.values())):
        return {"status": "failed", "error": "MOFChecker coverage/version/boolean contract rejected"}
    return dict(record, findings=findings(checks))


def inspect(path, max_sites):
    started = time.monotonic()
    record = {"name": path.stem, "cif_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "failed",
              "checks": {}, "scope": "Pinned coordination/connectivity heuristics; not topology identification or experimental synthesis proof"}
    try:
        from pymatgen.core import Structure
        from mofchecker import MOFChecker
        distribution = importlib.metadata.distribution("mofchecker")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        revision = direct.get("vcs_info", {}).get("commit_id")
        if revision != REVISION:
            raise ValueError("Install the verified MOFChecker commit; unversioned alternatives need separate validation")
        record.update(source_revision=revision, version=distribution.version,
                      source={"type": "software", "reference": "MOFChecker", "url": "https://github.com/lamalab-org/mofchecker/tree/" + REVISION})
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            structure = Structure.from_file(path)
            record["sites"] = len(structure)
            if len(structure) > max_sites:
                raise ValueError("Structure exceeds configured MOFChecker site limit")
            checker = MOFChecker(structure, symprec=None, angle_tolerance=None, primitive=False)
            for name in CHECKS:
                try:
                    value = getattr(checker, name)
                    if value is None:
                        raise ValueError("No result returned")
                    record["checks"][name] = {"status": "success", "value": bool(value)}
                except Exception as exc:
                    record["checks"][name] = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}
            record["warnings"] = list(dict.fromkeys(str(w.message) for w in captured))
        complete = sum(v["status"] == "success" for v in record["checks"].values())
        record.update(status="success" if complete == len(CHECKS) else "partial", completed_checks=complete,
                      expected_checks=len(CHECKS), findings=findings(record["checks"]))
    except Exception as exc:
        record.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
    record["elapsed_seconds"] = time.monotonic() - started
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifs", type=Path)
    parser.add_argument("--single", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-sites", type=int, default=2000)
    parser.add_argument("--candidate-timeout", type=int, default=180)
    args = parser.parse_args()
    if args.max_sites < 1 or args.candidate_timeout < 1 or bool(args.single) == bool(args.cifs):
        parser.error("Choose single or cifs and positive limits")
    if args.single:
        record = inspect(args.single, args.max_sites)
        with args.output.open("x") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        return 0 if record["status"] == "success" else 1
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for path in sorted(args.cifs.glob("*.cif")):
        result = args.output / (path.stem + ".json")
        command = [sys.executable, "-m", "mof_agent.mofcheck", "--single", str(path), "--output", str(result), "--max-sites", str(args.max_sites)]
        try:
            with (args.output / (path.stem + ".log")).open("w") as log:
                process = subprocess.run(command, stdout=log, stderr=log, timeout=args.candidate_timeout)
            if not result.is_file():
                raise RuntimeError("MOFChecker child failed without result, exit=" + str(process.returncode))
            row = json.loads(result.read_text())
            if process.returncode and row.get("status") == "success":
                raise RuntimeError("MOFChecker child returned an inconsistent success")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            row = {"name": path.stem, "status": "failed", "cif_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "error": type(exc).__name__ + ": " + str(exc)}
        records.append(row)
        temporary = args.output / "predictions.tmp"
        temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "predictions.json")
    if not records:
        (args.output / "predictions.json").write_text("[]\n")
    print(json.dumps([{"name": r["name"], "status": r["status"]} for r in records]))
    return 0 if records and all(r["status"] == "success" for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
