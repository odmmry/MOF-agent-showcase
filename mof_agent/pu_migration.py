"""Fixed deployment contract for the stable QMOF P/U engineering migration."""
import hashlib
import json
import math


PROFILE = "qmof-stable-migration-v1"
NORMALIZATION = "wrapped-sorted-p1-v1"
GATES = {"minimum_AUC_gain_over_original_baseline": 0.0,
         "paired_group_AUC_gain_CI95_lower_must_exceed": 0.0,
         "maximum_AUC_loss_vs_original_PU": 0.005,
         "minimum_P_domain_coverage_all_drawn": 0.8,
         "minimum_U_domain_coverage_all_drawn": 0.8,
         "minimum_P_effective_selected_recall_all_drawn": 0.8,
         "minimum_common_test_coverage_fraction": 1.0}


def numeric_model_hash(model):
    return hashlib.sha256(json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def check_protocol(protocol):
    if (protocol.get("protocol_version") != PROFILE or protocol.get("graph_policy") != "stable-v1" or
            protocol.get("reference_normalization") != NORMALIZATION or protocol.get("gates") != GATES or
            protocol.get("model") != {"kind": "logistic", "C": 1.0, "max_iter": 2000, "class_weight": "balanced"} or
            protocol.get("seed") != 20261110 or protocol.get("bootstrap_groups") != 2000 or
            protocol.get("legacy_weight") != 0.0 or protocol.get("legacy_feature_decimal_places") != 5 or
            protocol.get("include_legacy_features") is not True or protocol.get("validation_U_selection_budget") != .1):
        raise ValueError("Stable migration protocol differs from the frozen fixed-parameter contract")


def gate_results(report):
    def value(x, fraction=False):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or (fraction and not 0 <= x <= 1):
            raise ValueError("Nonfinite/invalid stable migration metric")
        return x
    comparison, coverage = report["comparison"], report["coverage"]
    new = value(comparison["stable_PU"]["source_ROC_AUC"], True)
    old = value(comparison["original_baseline"]["source_ROC_AUC"], True)
    prior_pu = value(comparison["original_PU"]["source_ROC_AUC"], True)
    observations = {
        "minimum_AUC_gain_over_original_baseline": new - old,
        "paired_group_AUC_gain_CI95_lower_must_exceed": value(report["paired_group_AUC_gain_over_original"]["CI95"][0]),
        "maximum_AUC_loss_vs_original_PU": prior_pu - new,
        "minimum_P_domain_coverage_all_drawn": value(coverage["P_domain_all_drawn"], True),
        "minimum_U_domain_coverage_all_drawn": value(coverage["U_domain_all_drawn"], True),
        "minimum_P_effective_selected_recall_all_drawn": value(coverage["P_effective_selected_recall_all_drawn"], True),
        "minimum_common_test_coverage_fraction": value(coverage["common_test_fraction"], True)}
    result = {}
    for key, bound in GATES.items():
        observed = observations[key]
        passed = (observed < bound or observed == bound) if key.startswith("maximum") else (
            observed > bound if key in {"minimum_AUC_gain_over_original_baseline", "paired_group_AUC_gain_CI95_lower_must_exceed"} else observed >= bound)
        result[key] = {"value": observed, "bound": bound, "passed": bool(passed)}
    return result


def verify_stable_artifact(meta, root):
    """Reject simple graph-policy relabeling; bind the model and AD to its audit."""
    validation = meta.get("graph_validation", {})
    if (not isinstance(validation, dict) or validation.get("profile") != PROFILE or validation.get("proof_file") != "migration_proof.json" or
            validation.get("protocol_file") != "migration_protocol.json"):
        raise ValueError("stable-v1 requires separately verified migration proof, not relabeled legacy metadata")
    if not {"migration_proof.json", "migration_protocol.json"} <= set(meta["resources_sha256"]):
        raise ValueError("Stable migration proof resources are not hashed")
    protocol_path = root / "migration_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    check_protocol(protocol)
    proof = json.loads((root / "migration_proof.json").read_text())
    report = proof["evaluation"]
    actual_gates = gate_results(report)
    if (not all(g["passed"] for g in actual_gates.values()) or report.get("gates") != actual_gates or
            proof.get("protocol_sha256") != hashlib.sha256(protocol_path.read_bytes()).hexdigest() or
            proof.get("numeric_model_sha256") != numeric_model_hash(meta["logistic"]) or
            proof.get("domain_sha256") != meta["resources_sha256"]["domain.npz"] or
            proof.get("manifest_sha256") != meta["manifest_sha256"] or
            protocol.get("manifest_sha256") != meta["manifest_sha256"] or
            proof.get("domain_threshold") != meta["domain_threshold"] or
            proof.get("validation_threshold") != meta["validation_threshold"] or
            proof.get("backbone_assets_sha256") != meta.get("backbone_assets_sha256") or
            meta.get("legacy_weight") != 0 or meta.get("include_legacy_features") is not True or
            meta.get("legacy_feature_decimal_places") != 5 or
            meta.get("reference_normalization") != NORMALIZATION or meta.get("model_type") != "logistic"):
        raise ValueError("Stable migration gate/model/domain proof failed")
    if meta.get("diagnostic_only") is False:
        if not {"runtime_parity.json", "parity_protocol.json"} <= set(meta["resources_sha256"]):
            raise ValueError("Stable deployment requires completed runtime parity proof")
        parity_protocol_path = root / "parity_protocol.json"
        parity_protocol = json.loads(parity_protocol_path.read_text())
        parity = json.loads((root / "runtime_parity.json").read_text())
        if (proof.get("runtime_parity_protocol_sha256") != hashlib.sha256(parity_protocol_path.read_bytes()).hexdigest() or
                parity.get("numeric_model_sha256") != numeric_model_hash(meta["logistic"]) or
                parity.get("domain_sha256") != meta["resources_sha256"]["domain.npz"] or
                parity.get("backbone_assets_sha256") != meta["backbone_assets_sha256"] or
                not runtime_parity_passed(parity, parity_protocol, report["coverage"]["scored_test"])):
            raise ValueError("Stable runtime parity proof failed")


def runtime_parity_passed(report, protocol, expected_vectors):
    if (protocol.get("profile") != "qmof-stable-runtime-parity-v1" or
            protocol.get("numeric_score_tolerance") != 1e-10 or protocol.get("raw_CIF_score_tolerance") != 1e-6 or
            protocol.get("domain_distance_tolerance") != 1e-8 or len(protocol.get("records", [])) != 21):
        return False
    rows = report.get("rows", [])
    expected = {r["id"]: r["cif_sha256"] for r in protocol["records"]}
    if (len(rows) != len(expected) or {r.get("id") for r in rows} != set(expected) or
            report.get("numeric_vectors_checked") != expected_vectors or report.get("program_sources_unchanged") is not True):
        return False
    differences = [report.get("numeric_max_score_difference")]
    if not _within(differences[0], 1e-10) or not _within(report.get("numeric_max_domain_difference"), 1e-8):
        return False
    for row in rows:
        if (row.get("cif_sha256") != expected[row["id"]] or row.get("status") != "success" or
                not _within(row.get("score_difference"), 1e-6) or not _within(row.get("domain_distance_difference"), 1e-8) or
                row.get("domain_flag_matches") is not True or row.get("normalized_input_matches") is not True):
            return False
    return True


def _within(value, bound):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= bound
