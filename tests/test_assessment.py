import json
import copy
import sys
import tempfile
import unittest
from pathlib import Path

from mof_agent.assessment import read_config, validate_tool_result, rank_candidates, assign_priority, compare_temperature_target
from mof_agent.structure import metadata_conflicts


class AssessmentContractTests(unittest.TestCase):
    def test_minimum_temperature_uses_full_interval_and_preserves_domain(self):
        result = {"status": "success", "thermal_stability_C": 300,
                  "uncertainty": {"empirical_interval_C": [250, 350]},
                  "applicability_domain": {"out_of_domain": True}}
        self.assertEqual(compare_temperature_target(result, 250),
                         {"relation": "interval_at_or_above", "domain": "outside"})
        self.assertEqual(compare_temperature_target(result, 350)["relation"], "interval_crosses")
        self.assertEqual(compare_temperature_target(result, 351)["relation"], "interval_below")

    def test_minimum_temperature_distinguishes_point_only_from_failed_prediction(self):
        result = {"status": "success", "thermal_stability_C": 300, "applicability_domain": None}
        self.assertEqual(compare_temperature_target(result, 300),
                         {"relation": "point_at_or_above", "domain": "unknown"})
        self.assertEqual(compare_temperature_target(dict(result, status="failed"), 300),
                         {"relation": "unavailable", "domain": "unknown"})

    def test_configuration_notice_cannot_mask_an_additional_chemistry_warning(self):
        from mof_agent.thermal import EXPERIMENTAL_SAMPLING_WARNING
        base = {"structure": {"status": "success", "ordered": True, "has_atomic_overlap": False,
                              "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                "synth": {"status": "success", "CLscore": .4, "graph_policy": "stable-v1", "warnings": ["cross-domain reference"]},
                "thermal": {"status": "success", "thermal_stability_C": 300., "warnings": []}, "rules": []}
        clean, warning = dict(copy.deepcopy(base), id="mof5"), dict(copy.deepcopy(base), id="zif8")
        warning["synth"]["CLscore"] = .8
        warning["thermal"]["warnings"] = ["Open Babel aromatic-bond warning"]
        for candidate in [clean, warning]:
            candidate["priority"] = assign_priority(candidate)
        self.assertEqual([c["id"] for c in rank_candidates([warning, clean])], ["mof5", "zif8"])
        counts = [len(c["priority"]["issues"]) for c in [clean, warning]]
        for candidate in [clean, warning]:
            candidate["thermal"]["geometry_random_policy"] = {"name": "darwin-rand-v1", "experimental": True}
            candidate["thermal"]["warnings"].append(EXPERIMENTAL_SAMPLING_WARNING)
            candidate["priority"] = assign_priority(candidate)
        self.assertEqual([len(c["priority"]["issues"]) for c in [clean, warning]], [n + 1 for n in counts])
        self.assertEqual([c["id"] for c in rank_candidates([warning, clean])], ["mof5", "zif8"])
        self.assertIn("thermal 工具报告警告", warning["priority"]["issues"])
        self.assertNotIn("thermal 工具报告警告", clean["priority"]["issues"])

    def test_experimental_profile_remains_a_risk_if_warning_text_is_missing(self):
        candidate = {"structure": {"status": "success", "ordered": True, "has_atomic_overlap": False,
                                   "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                     "synth": {"status": "success"}, "thermal": {"status": "success", "warnings": [],
                         "geometry_random_policy": {"name": "darwin-rand-v1", "experimental": True}}, "rules": []}
        self.assertEqual(assign_priority(candidate)["grade"], "C")

    def ranking_candidate(self, name, legacy, reference, temperature=300., interval=None):
        thermal = {"status": "success", "thermal_stability_C": temperature,
                   "applicability_domain": {"out_of_domain": False}}
        if interval:
            thermal["uncertainty"] = {"empirical_interval_C": interval}
        return {"id": name, "priority": {"grade": "C", "issues": ["warning"]},
                "synth": {"status": "success", "CLscore": legacy, "mof_pu_reference": reference}, "thermal": thermal}

    def test_peer_group_does_not_mix_legacy_and_new_score_scales(self):
        r = {"status": "success", "score": .01, "applicability_domain": {"out_of_domain": False}, "model_sha256": {"m": "same"}}
        a = self.ranking_candidate("a", .9, r)
        b = self.ranking_candidate("b", .8, dict(r, score=1., applicability_domain={"out_of_domain": True}))
        ranked = rank_candidates([b, a])
        self.assertEqual([c["id"] for c in ranked], ["a", "b"])
        self.assertTrue(all(c["priority"]["ranking_basis"]["synthesis"] == "legacy_CLscore" for c in ranked))

    def test_different_new_artifacts_are_not_compared_directly(self):
        r = {"status": "success", "score": .01, "applicability_domain": {"out_of_domain": False}, "metadata_sha256": "one"}
        a = self.ranking_candidate("a", .9, r)
        b = self.ranking_candidate("b", .8, dict(r, score=.99, metadata_sha256="two"))
        self.assertEqual([c["id"] for c in rank_candidates([b, a])], ["a", "b"])

    def test_thermal_peers_use_all_points_if_one_interval_is_missing(self):
        a = self.ranking_candidate("a", .5, {}, 400., [200., 600.])
        b = self.ranking_candidate("b", .5, {}, 300.)
        ranked = rank_candidates([b, a])
        self.assertEqual([c["id"] for c in ranked], ["a", "b"])
        self.assertEqual(a["priority"]["ranking_basis"]["thermal"], "point_prediction")

    def test_different_geometry_sampling_profiles_abstain_from_thermal_comparison(self):
        a = self.ranking_candidate("a", .5, {}, 200.)
        b = self.ranking_candidate("b", .5, {}, 500.)
        b["thermal"]["geometry_random_policy"] = {"name": "darwin-rand-v1", "experimental": True}
        ranked = rank_candidates([b, a])
        self.assertEqual([c["id"] for c in ranked], ["a", "b"])
        self.assertEqual(a["priority"]["ranking_basis"]["thermal"], "none")

    def test_different_legacy_models_abstain_and_use_common_thermal(self):
        a = self.ranking_candidate("a", .99, {}, 200.)
        b = self.ranking_candidate("b", .01, {}, 300.)
        a["synth"]["bag"], b["synth"]["bag"] = 1, 100
        ranked = rank_candidates([a, b])
        self.assertEqual([c["id"] for c in ranked], ["b", "a"])
        self.assertEqual(a["priority"]["ranking_basis"]["synthesis"], "none")

    def test_venv_interpreter_symlink_is_not_dereferenced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            interpreter = root / ".venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            config = {"project_root": ".", "synth": {"python": ".venv/bin/python", "runtime": "runtime"},
                      "thermal": {"python": ".venv/bin/python", "runtime": "runtime"},
                      "knowledge_database": "kb.sqlite"}
            (root / "config.json").write_text(json.dumps(config))
            actual = read_config(root / "config.json")["synth"]["python"]
            self.assertEqual(actual, str(interpreter.parent.resolve() / interpreter.name))
            self.assertNotEqual(actual, str(interpreter.resolve()))

    def test_wrong_hash_or_ensemble_claim_is_rejected(self):
        result = {"status": "success", "CLscore": .8, "bag": 2, "model_scores": [.8, .8],
                  "cif_sha256": "correct", "model_revision": "pinned"}
        self.assertEqual(validate_tool_result("synth", result, "wrong")["status"], "failed")
        result["model_scores"] = [.2, .2]
        self.assertEqual(validate_tool_result("synth", result, "correct")["status"], "failed")

    def test_invalid_optional_reference_retains_legacy_score(self):
        result = {"status": "success", "CLscore": .8, "bag": 2, "model_scores": [.8, .8],
                  "cif_sha256": "correct", "model_revision": "pinned",
                  "mof_pu_reference": {"status": "success", "score": float("nan")}}
        validated = validate_tool_result("synth", result, "correct")
        self.assertEqual(validated["status"], "success")
        self.assertEqual(validated["CLscore"], .8)
        self.assertEqual(validated["mof_pu_reference"]["status"], "failed")
        self.assertNotIn("score", validated["mof_pu_reference"])

    def test_malformed_reference_does_not_abort_valid_legacy_result(self):
        result = {"status": "success", "CLscore": .8, "bag": 2, "model_scores": [.8, .8],
                  "cif_sha256": "correct", "model_revision": "pinned", "mof_pu_reference": None}
        validated = validate_tool_result("synth", result, "correct")
        self.assertEqual(validated["status"], "success")
        self.assertEqual(validated["mof_pu_reference"]["status"], "failed")

    def test_optional_reference_requires_full_legacy_ensemble(self):
        reference = {"status": "success", "score": .9, "raw_model_score": .9, "diagnostic_only": False,
                     "experimental_probability": False, "validation_scope": "fixture", "model_sha256": {"model": "hash"},
                     "training_manifest_sha256": "fixture", "applicability_domain": {"out_of_domain": False,
                         "distance_5nn_standardized_rms": .1, "training_LOO95_threshold": 1.}}
        result = {"status": "success", "CLscore": .8, "bag": 1, "model_scores": [.8],
                  "cif_sha256": "correct", "model_revision": "pinned", "mof_pu_reference": reference}
        validated = validate_tool_result("synth", result, "correct")
        self.assertEqual(validated["status"], "success")
        self.assertEqual(validated["mof_pu_reference"]["status"], "failed")
        result.update(bag=100, model_scores=[.8] * 100, graph_policy="stable-v1")
        reference.update(input_graph_policy="legacy", ranking_eligible=True)
        self.assertEqual(validate_tool_result("synth", result, "correct")["mof_pu_reference"]["status"], "failed")
        reference["ranking_eligible"] = False
        validated = validate_tool_result("synth", result, "correct")
        self.assertEqual(validated["mof_pu_reference"]["status"], "success")

    def test_old_graph_reference_cannot_reorder_stable_candidates(self):
        r = {"status": "success", "score": .99, "ranking_eligible": False,
             "applicability_domain": {"out_of_domain": False}}
        a = self.ranking_candidate("a", .7, r)
        b = self.ranking_candidate("b", .8, dict(r, score=.01))
        a["synth"]["graph_policy"] = b["synth"]["graph_policy"] = "stable-v1"
        ranked = rank_candidates([a, b])
        self.assertEqual([c["id"] for c in ranked], ["b", "a"])
        self.assertEqual(a["priority"]["ranking_basis"]["synthesis"], "stable_CLscore")

    def test_nonfinite_or_imputed_temperature_is_rejected(self):
        result = {"status": "success", "thermal_stability_C": 300., "feature_count": 2,
                  "matched_features": 1, "imputed_features": ["x"], "features": {"x": 1.},
                  "cif_sha256": "a", "model_revision": "pinned"}
        self.assertEqual(validate_tool_result("thermal", result, "a")["status"], "failed")

    def test_bad_intervals_and_domain_flags_cannot_drive_ranking(self):
        base = {"status": "success", "thermal_stability_C": 300., "feature_count": 1,
                "matched_features": 1, "imputed_features": [], "features": {"x": 1.},
                "cif_sha256": "a", "model_revision": "pinned"}
        for interval in [[float("nan"), 400.], [400., 500.], [200.], "invalid"]:
            with self.subTest(interval=interval):
                result = dict(base, uncertainty={"empirical_interval_C": interval})
                self.assertEqual(validate_tool_result("thermal", result, "a")["status"], "failed")
        result = dict(base, applicability_domain={"distance": 2., "training_leave_one_out_95pct": 1., "out_of_domain": False})
        self.assertEqual(validate_tool_result("thermal", result, "a")["status"], "failed")

    def test_malformed_worker_objects_cannot_abort_assessment_or_leak_failed_values(self):
        self.assertEqual(validate_tool_result("thermal", None, "a")["status"], "failed")
        base = {"status": "success", "thermal_stability_C": 300., "feature_count": 1,
                "matched_features": 1, "imputed_features": [], "features": {"x": 1.},
                "cif_sha256": "a", "model_revision": "pinned"}
        for fields in [{"features": [1.]}, {"uncertainty": None}, {"warnings": None}, {"warnings": "warning"},
                       {"geometry_random_policy": None}, {"geometry_random_policy": {"name": "platform-native", "experimental": True}},
                       {"geometry_random_policy": {"name": "darwin-rand-v1", "experimental": "false"}}]:
            self.assertEqual(validate_tool_result("thermal", dict(base, **fields), "a")["status"], "failed")
        failed = validate_tool_result("synth", {"status": "failed", "CLscore": .9, "mof_pu_reference": {"score": 1.},
                                                "uncertainty": {"empirical_interval_C": [200., 400.]}}, "a")
        self.assertNotIn("mof_pu_reference", failed)
        self.assertNotIn("uncertainty", failed)
        result = dict(base, thermal_stability_C=float("nan"))
        self.assertEqual(validate_tool_result("thermal", result, "a")["status"], "failed")

    def test_failed_result_cannot_leak_a_temperature_to_report(self):
        result = validate_tool_result("thermal", {"status": "failed", "thermal_stability_C": 500}, "a")
        self.assertNotIn("thermal_stability_C", result)

    def test_malformed_failed_worker_metadata_cannot_crash_priority_or_ranking(self):
        for malformed in [{"warnings": None}, {"geometry_random_policy": None},
                          {"geometry_random_policy": {"name": "darwin-rand-v1", "experimental": "true"}}]:
            with self.subTest(malformed=malformed):
                thermal = validate_tool_result("thermal", dict(status="failed", thermal_stability_C=500., **malformed), "a")
                candidate = {"id": "candidate", "structure": {"status": "success", "ordered": True,
                    "has_atomic_overlap": False, "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                    "synth": {"status": "failed"}, "thermal": thermal, "rules": []}
                candidate["priority"] = assign_priority(candidate)
                self.assertEqual(rank_candidates([candidate])[0]["priority"]["grade"], "C")
                self.assertNotIn("thermal_stability_C", thermal)
                self.assertIn("Worker contract rejected", thermal["error"])

    def test_explicit_metal_metadata_conflict_is_reported(self):
        conflicts = metadata_conflicts({"metal_nodes": ["Cu"]}, {"status": "success", "metals": ["Zn"]})
        self.assertEqual(conflicts[0]["structure"], ["Zn"])

    def test_priority_retains_missing_evidence_and_is_stable(self):
        base = {"structure": {"status": "success", "ordered": True, "has_atomic_overlap": False,
                              "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                "synth": {"status": "success", "CLscore": .8}, "thermal": {"status": "success", "thermal_stability_C": 300},
                "rules": [{"judgment": "draft", "topic": "synthesis"}], "confirmed_synthesis_support": False}
        self.assertEqual(assign_priority(base)["grade"], "B")
        a = dict(base, id="a", priority=assign_priority(base))
        b = dict(base, id="b", priority=assign_priority(base))
        self.assertEqual([c["id"] for c in rank_candidates([b, a])], ["a", "b"])

    def test_unvalidated_cross_domain_model_warning_changes_priority(self):
        from mof_agent.synth import LEGACY_DOMAIN_WARNING
        candidate = {"structure": {"status": "success", "ordered": True, "has_atomic_overlap": False,
                                    "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                     "synth": {"status": "success", "CLscore": .99, "warnings": [LEGACY_DOMAIN_WARNING]},
                     "thermal": {"status": "success", "thermal_stability_C": 300},
                     "rules": [], "confirmed_synthesis_support": True}
        self.assertEqual(assign_priority(candidate)["grade"], "C")

    def test_successful_separate_reference_domain_flag_does_not_change_primary_priority(self):
        candidate = {"structure": {"status": "success", "ordered": True, "has_atomic_overlap": False,
                                    "metals": ["Zn"], "has_carbon": True, "overlap_check": "completed"},
                     "synth": {"status": "success", "graph_policy": "stable-v1", "CLscore": .9},
                     "thermal": {"status": "success", "thermal_stability_C": 300.}, "rules": []}
        before = assign_priority(candidate)
        candidate["synth"]["mof_pu_reference"] = {"status": "success", "ranking_eligible": False,
                                                   "applicability_domain": {"out_of_domain": True}}
        self.assertEqual(assign_priority(candidate), before)


if __name__ == "__main__":
    unittest.main()
