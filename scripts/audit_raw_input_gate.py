"""Post-hoc composition with the existing basic CIF gate; no model or threshold change."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mof_agent.structure import inspect_cif
from scripts.benchmark_pu_raw_multisource import checked_fit, checked_manifest, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "evaluation", "fit", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exposed-v3", action="store_true", help="Post-hoc historical stress audit, never alter the frozen main evaluator")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frozen, request = checked_fit(args.fit)
    if args.exposed_v3:
        if sha(args.data / "manifest.json") != "5ffbe24787e6fed561189a56f62133cdc10c875a4c5d95f7955cfbca66cde808":
            raise ValueError("Wrong exposed historical population")
        manifest = json.loads((args.data / "manifest.json").read_text())
        if {row["split"] for row in manifest["records"]} != {"test"}:
            raise ValueError("Historical stress population changed")
    else:
        manifest = checked_manifest(args.data / "manifest.json", request["fit_configuration"]["holdout_manifest_sha256"], "holdout")
    predictions = json.loads((args.evaluation / "predictions.json").read_text())
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Duplicate prediction identities")
    source = {row["id"]: row for row in manifest["records"]}
    if any(name not in source or source[name]["observed_label"] != row["observed_label"] for name, row in by_id.items()):
        raise ValueError("Prediction/source identity or label mismatch")
    input_paths = [args.data / "manifest.json", args.evaluation / "predictions.json", args.evaluation / "metrics.json",
                   args.fit / "frozen_fit.json", Path(__file__).resolve(), ROOT / "mof_agent/structure.py"]
    hashes = {str(path): sha(path) for path in input_paths}
    args.output.mkdir(parents=True)
    (args.output / "protocol.json").write_text(json.dumps({"scope": __doc__, "timing": "After scores were exposed; diagnostic composition only, not a new blind test",
         "population": "historical exposed V3" if args.exposed_v3 else "V4 reserved population after evaluation",
         "production_policy": "Existing inspect_cif defaults: ordered, metal/carbon, parsed, no distinct-site overlap below 0.5 A",
         "inputs_sha256": hashes, "does_not_include": ["new prediction", "thermal", "MOFChecker", "rules/retrieval", "LLM", "deployment qualification"]}, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    results = []
    for index, row in enumerate(manifest["records"]):
        result = {"id": row["id"], "observed_label": row["observed_label"], "preparation_status": row["status"], "basic_eligible": False}
        if row["status"] == "success":
            path = args.data / "cifs" / (row["id"] + ".cif")
            if sha(path) != row["cif_sha256"]:
                raise ValueError("Frozen CIF changed")
            structure = inspect_cif(path)
            result["structure"] = structure
            result["basic_eligible"] = bool(structure.get("status") == "success" and structure.get("ordered") and
                 not structure.get("has_atomic_overlap") and structure.get("has_carbon") and structure.get("metals"))
        else:
            result["error"] = row.get("error", "Preparation failed, retained")
        predicted = by_id.get(row["id"])
        result["scored"] = predicted is not None
        result["basic_and_model_domain"] = bool(result["basic_eligible"] and predicted is not None and not predicted["out_of_domain"])
        result["selected_basic_and_domain"] = bool(result["basic_and_model_domain"] and predicted["scores"][frozen["primary"]] >= frozen["thresholds"][frozen["primary"]])
        results.append(result)
        if (index + 1) % 100 == 0:
            print("Basic gate audited", index + 1, flush=True)
    summary = {"scope": __doc__, "timing": "Post-hoc input-policy diagnostic, no retuning",
               "rows": len(results), "by_label": {}}
    for value, name in [(1, "P"), (0, "U")]:
        subset = [row for row in results if row["observed_label"] == value]
        summary["by_label"][name] = {"all_drawn": len(subset),
            "basic_eligible": sum(row["basic_eligible"] for row in subset),
            "scored": sum(row["scored"] for row in subset),
            "basic_and_model_domain": sum(row["basic_and_model_domain"] for row in subset),
            "selected_basic_and_domain": sum(row["selected_basic_and_domain"] for row in subset),
            "basic_and_model_domain_fraction_all_drawn": sum(row["basic_and_model_domain"] for row in subset) / len(subset)}
    summary["unqualified"] = True
    summary["caveat"] = "Actual basic-check function only; composed eligibility does not show complete Agent/thermal/knowledge performance or laboratory feasibility"
    if any(sha(path) != expected for path, expected in hashes.items()):
        raise RuntimeError("Audit source/input changed during execution")
    for name, value in [("results.json", results), ("summary.json", summary)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
