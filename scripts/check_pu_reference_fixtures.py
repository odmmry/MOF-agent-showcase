"""Require the qualified fixed P/U artifact's 21-case inference contracts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/pu_stable_smoke/reference.json")
    parser.add_argument("--model", type=Path, default=ROOT / "data/models/pu_stable_v1")
    args = parser.parse_args()
    from mof_agent.pu_reference import PuReference
    model = PuReference(args.model)
    reference = json.loads(args.reference.read_text())
    if reference["tolerances"] != {"PU_score": 1e-6, "domain_distance": 1e-8, "primary_CLscore": 1e-5}:
        raise ValueError("Qualified stable P/U numerical gates changed")
    predictions = json.loads(args.predictions.read_text())
    actual = {r["name"]: r for r in predictions}
    expected = {r["name"]: r for r in reference["records"]}
    failures, rows = [], []
    if model.metadata_sha256 != reference["model_metadata_sha256"]:
        failures.append("Qualified model metadata differs")
    if set(actual) != set(expected) or len(actual) != len(predictions):
        failures.append("Missing, duplicate or unexpected fixture output")
    for name, prior in expected.items():
        current = actual.get(name, {}); pu = current.get("mof_pu_reference", {})
        errors = []
        if (current.get("status") != "success" or pu.get("status") != "success" or current.get("bag") != 100 or
                current.get("cif_sha256") != prior["cif_sha256"] or current.get("graph_policy") != "stable-v1" or
                pu.get("input_graph_policy") != "stable-v1" or pu.get("ranking_eligible") is not True or
                pu.get("diagnostic_only") is not False or pu.get("experimental_probability") is not False or
                pu.get("metadata_sha256") != model.metadata_sha256):
            errors.append("Input, success, graph, ensemble, model identity or score-semantics contract failed")
        if (pu.get("normalized_cif_sha256") != prior["normalized_cif_sha256"] or
                pu.get("input_ensemble", {}).get("cif_sha256") != prior["normalized_cif_sha256"]):
            errors.append("Reference descriptors and ensemble do not share the frozen normalized CIF")
        domain = pu.get("applicability_domain", {})
        if domain.get("out_of_domain") != prior["out_of_domain"]:
            errors.append("Applicability flag differs")
        differences = {}
        for field, value, expected_value in [("PU_score", pu.get("score"), prior["PU_score"]),
                ("domain_distance", domain.get("distance_5nn_standardized_rms"), prior["domain_distance"]),
                ("primary_CLscore", current.get("CLscore"), prior["primary_CLscore"])]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append("Missing/nonfinite value: " + field)
                continue
            differences[field] = abs(value - expected_value)
            if differences[field] > reference["tolerances"][field]:
                errors.append("Frozen numerical gate exceeded: " + field)
        rows.append({"name": name, "status": "failed" if errors else "success", "differences": differences, "errors": errors})
        failures.extend(name + ": " + e for e in errors)
    result = {"status": "failed" if failures else "success", "rows": rows, "failures": failures,
              "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "model_metadata_sha256": model.metadata_sha256,
              "scope": "21 already exposed QMOF DFT implementation fixtures, not new prediction accuracy or general raw-input validation"}
    print("MOF_PU_FIXTURE_AUDIT:" + json.dumps(result, allow_nan=False))
    print("MOF_PU_FIXTURE_PREDICTIONS:" + json.dumps(predictions, allow_nan=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
