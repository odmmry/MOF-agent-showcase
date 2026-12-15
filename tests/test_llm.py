import copy
import io
import http.client
import json
import os
import unittest
import urllib.error
from unittest.mock import patch, Mock

from mof_agent.llm import validate_explanation, explain, disclosure_requirements, EvidenceValidationError


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {"id": "c1", "display_name": "test", "metadata": {}, "priority": {},
                          "synth": {"status": "success"}, "thermal": {"status": "success"},
                          "confirmed_synthesis_support": False}
        self.facts = [{"id": "structure:c1", "supports": ["structure"]},
                      {"id": "synth:c1", "supports": []}, {"id": "thermal:c1", "supports": ["thermal"]}]
        self.valid = {"candidate_id": "c1", "summary": "仍需实验验证。", "assessments": [
            {"topic": "structure", "judgment": "supported", "explanation": "结构已解析。", "evidence_ids": ["structure:c1"]},
            {"topic": "synthesis", "judgment": "unknown", "explanation": "合成证据不足。", "evidence_ids": ["synth:c1"]},
            {"topic": "thermal", "judgment": "risk", "explanation": "温度预测仍需验证。", "evidence_ids": ["thermal:c1"]}],
            "questions": ["是否有可参考的实验条件？"], "limitations": ["模型不是实验真值。"]}

    def test_cited_unknown_explanation_is_accepted(self):
        self.assertEqual(validate_explanation(self.valid, self.candidate, self.facts), self.valid)

    def test_fabricated_reference_is_rejected(self):
        payload = copy.deepcopy(self.valid)
        payload["assessments"][0]["evidence_ids"] = ["invented-paper"]
        with self.assertRaises(Exception):
            validate_explanation(payload, self.candidate, self.facts)

    def test_uncalibrated_score_cannot_support_synthesis(self):
        payload = copy.deepcopy(self.valid)
        payload["assessments"][1]["judgment"] = "supported"
        with self.assertRaises(ValueError):
            validate_explanation(payload, self.candidate, self.facts)

    def test_rewritten_temperature_or_url_is_rejected(self):
        for text in ["温度为 999 °C", "参考 https://invented.example", "保证可合成"]:
            payload = copy.deepcopy(self.valid)
            payload["summary"] = text
            with self.assertRaises(ValueError):
                validate_explanation(payload, self.candidate, self.facts)

    def test_conflict_cannot_be_omitted(self):
        candidate = dict(self.candidate, metadata_conflicts=[{"field": "metal_nodes"}])
        with self.assertRaises(ValueError):
            validate_explanation(self.valid, candidate, self.facts)

    def test_warning_domain_and_failure_cannot_be_hidden_by_other_citations(self):
        for changes, topic, evidence_id in [
            ({"thermal": {"status": "failed"}}, "thermal", "thermal:c1"),
            ({"synth": {"status": "success", "warnings": ["cross-domain"]}}, "synthesis", "synth:c1"),
            ({"thermal": {"status": "success", "applicability_domain": {"out_of_domain": True}}}, "thermal", "thermal:c1"),
            ({"synth": {"status": "success", "mof_pu_reference": {"status": "success", "ranking_eligible": False}}}, "synthesis", "synth:c1"),
            ({"thermal": {"status": "success", "geometry_random_policy": {"experimental": True}}}, "thermal", "thermal:c1"),
        ]:
            with self.subTest(changes=changes):
                candidate = dict(self.candidate, **changes)
                payload = copy.deepcopy(self.valid)
                item = next(item for item in payload["assessments"] if item["topic"] == topic)
                # Merely mentioning the topic while citing an unrelated valid
                # fact used to pass for risk/unknown judgments.
                item["evidence_ids"] = ["structure:c1"]
                with self.assertRaises(EvidenceValidationError) as error:
                    validate_explanation(payload, candidate, self.facts)
                self.assertEqual(error.exception.code, "missing_critical_evidence")
                item["evidence_ids"] = [evidence_id]
                self.assertEqual(validate_explanation(payload, candidate, self.facts), payload)

    def test_successful_prediction_does_not_erase_its_domain_warning(self):
        candidate = dict(self.candidate, thermal={"status": "success", "applicability_domain": {"out_of_domain": True}})
        payload = copy.deepcopy(self.valid)
        payload["assessments"][2]["judgment"] = "supported"
        with self.assertRaises(EvidenceValidationError) as error:
            validate_explanation(payload, candidate, self.facts)
        self.assertEqual(error.exception.code, "missing_critical_evidence")
        payload["assessments"].append({"topic": "thermal", "judgment": "risk", "explanation": "描述符域外，适用性尚未验证。",
                                      "evidence_ids": ["thermal:c1"]})
        validate_explanation(payload, candidate, self.facts)

    def test_structure_findings_need_the_quality_evidence(self):
        candidate = dict(self.candidate, structure_checks={"status": "success", "findings": ["undercoordinated metal"]})
        facts = self.facts + [{"id": "structure-quality:c1", "kind": "tool", "supports": ["structure"]}]
        with self.assertRaises(EvidenceValidationError):
            validate_explanation(self.valid, candidate, facts)
        payload = copy.deepcopy(self.valid)
        payload["assessments"].append({"topic": "structure", "judgment": "risk", "explanation": "配位检查提示异常，需人工核对。",
                                      "evidence_ids": ["structure-quality:c1"]})
        validate_explanation(payload, candidate, facts)

    def test_dependency_deprecation_is_not_a_structure_risk_finding(self):
        candidate = dict(self.candidate, structure_checks={"status": "success", "findings": [],
            "warnings": ["A dependency method is deprecated"]})
        self.assertEqual(disclosure_requirements(candidate, self.facts), [])
        validate_explanation(self.valid, candidate, self.facts)

    def test_evidence_section_can_disclose_a_tool_warning(self):
        candidate = dict(self.candidate, thermal={"status": "success", "warnings": ["chemical perception warning"]})
        payload = copy.deepcopy(self.valid)
        payload["assessments"][2]["judgment"] = "supported"
        payload["assessments"].append({"topic": "evidence", "judgment": "risk", "explanation": "热工具提示化学感知风险，需核查。",
                                      "evidence_ids": ["thermal:c1"]})
        validate_explanation(payload, candidate, self.facts)

    def test_reviewed_risks_and_draft_status_require_separate_coverage(self):
        facts = self.facts + [
            {"id": "rule:risk:1", "kind": "rule", "supports": [],
             "data": {"topic": "synthesis", "judgment": "risk", "expert_review": {"status": "approved"}}},
            {"id": "case:failure:1", "kind": "case", "supports": [],
             "data": {"topic": "synthesis", "synthesis_outcome": "failure", "expert_review": {"status": "approved"}}},
            {"id": "rule:draft:1", "kind": "rule", "supports": [],
             "data": {"topic": "thermal", "judgment": "draft", "expert_review": {"status": "draft"}}}]
        payload = copy.deepcopy(self.valid)
        requirements = disclosure_requirements(self.candidate, facts)
        self.assertEqual(len(requirements), 3)
        for fact_id in ["rule:risk:1", "case:failure:1", "rule:draft:1"]:
            with self.assertRaises(EvidenceValidationError):
                validate_explanation(payload, self.candidate, facts)
            payload["assessments"].append({"topic": "evidence" if "draft" in fact_id else "synthesis",
                "judgment": "unknown" if "draft" in fact_id else "risk",
                "explanation": "测试用证据限制，不能作为真实化学结论。", "evidence_ids": [fact_id]})
        validate_explanation(payload, self.candidate, facts)

    def test_reporting_a_pure_phase_does_not_cover_a_retrieved_mixture(self):
        facts = self.facts + [
            {"id": "case:pure:1", "kind": "case", "supports": [],
             "data": {"observation": {"kind": "reported_phase_pure"}}},
            {"id": "case:mixture:1", "kind": "case", "supports": [],
             "data": {"observation": {"kind": "reported_mixed_phases"}}},
        ]
        payload = copy.deepcopy(self.valid)
        payload["assessments"][1]["evidence_ids"] = ["case:pure:1"]
        with self.assertRaisesRegex(EvidenceValidationError, "reported-mixed-phases"):
            validate_explanation(payload, self.candidate, facts)
        payload["assessments"][1].update(explanation="参考记录报告混相，候选仍需核查相纯度。",
                                         evidence_ids=["case:pure:1", "case:mixture:1"])
        validate_explanation(payload, self.candidate, facts)

    def test_zero_pxrd_fraction_cannot_cover_missing_diffraction_fit(self):
        facts = self.facts + [
            {"id": "case:zero:1", "kind": "case", "supports": [],
             "data": {"observation": {"kind": "pxrd_target_fraction_zero"}}},
            {"id": "case:missing:1", "kind": "case", "supports": [],
             "data": {"observation": {"kind": "pxrd_phase_fit_missing"}}},
        ]
        payload = copy.deepcopy(self.valid)
        payload["assessments"][1]["evidence_ids"] = ["case:zero:1"]
        with self.assertRaisesRegex(EvidenceValidationError, "missing-pxrd-fit"):
            validate_explanation(payload, self.candidate, facts)
        payload["assessments"][1].update(explanation="一条记录拟合未分配目标相，另一条缺少拟合数据。",
                                         evidence_ids=["case:zero:1", "case:missing:1"])
        validate_explanation(payload, self.candidate, facts)

    def test_api_errors_do_not_export_credentials_or_provider_response(self):
        secret = "TEST-SECRET-DO-NOT-LOG"
        error = urllib.error.HTTPError("https://example.invalid", 400, "bad", {}, io.BytesIO(secret.encode()))
        opener = Mock()
        opener.open.side_effect = error
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret, "OPENAI_MODEL_ID": "test-model", "OPENAI_BASE_URL": "https://example.invalid/v1"}), patch("urllib.request.build_opener", return_value=opener):
            result = explain(self.candidate, self.facts, {"mode": "required"})
        self.assertEqual(result["status"], "failed")
        self.assertNotIn(secret, json.dumps(result))

    def test_transport_retry_does_not_consume_the_validation_retry(self):
        invalid = copy.deepcopy(self.valid)
        invalid["summary"] = "温度为 999 °C"
        def response(payload):
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(payload, ensure_ascii=False)}}]}).encode())
        opener = Mock()
        opener.open.side_effect = [http.client.IncompleteRead(b"partial", 100), response(invalid), response(self.valid)]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL_ID": "test-model", "OPENAI_BASE_URL": "https://example.invalid/v1"}), patch("urllib.request.build_opener", return_value=opener):
            result = explain(self.candidate, self.facts, {"mode": "required", "response_format": "text"})
        self.assertEqual(result["status"], "success")
        self.assertEqual(opener.open.call_count, 3)
        self.assertTrue(any(a.get("transport_error_type") == "IncompleteRead" for a in result["trace"]["attempts"]))
        self.assertTrue(any(a.get("validation_error_code") == "numeric_or_url" for a in result["trace"]["attempts"]))

    def test_repeated_transport_failures_are_bounded(self):
        opener = Mock()
        opener.open.side_effect = http.client.IncompleteRead(b"private-provider-body", 100)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL_ID": "test-model", "OPENAI_BASE_URL": "https://example.invalid/v1"}), patch("urllib.request.build_opener", return_value=opener):
            result = explain(self.candidate, self.facts, {"mode": "required"})
        self.assertEqual(result["status"], "failed")
        self.assertEqual(opener.open.call_count, 2)
        self.assertNotIn("private-provider-body", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
