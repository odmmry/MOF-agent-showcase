import tempfile
import unittest
from pathlib import Path

from mof_agent.assessment import evidence_for, relevant_exact_success, retrieve_cases
from mof_agent.knowledge import KnowledgeStore


class CaseRetrievalTests(unittest.TestCase):
    def test_material_claim_excludes_mismatched_cases_and_preserves_conflicting_exact_history(self):
        record = {"id": "test.co", "kind": "case", "topic": "synthesis", "title": "Fixture",
                  "text": "Synthetic test data", "material_id": "declared", "retrieval_scope": "same_material",
                  "metal_nodes": ["Co", "Zn"], "synthesis_outcome": "success",
                  "source": {"type": "test", "reference": "TEST-ONLY"},
                  "expert_review": {"status": "approved", "reviewer": "fixture", "reviewed_at": "fixture"}}
        digest = "c" * 64
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "cases.sqlite")
            try:
                store.import_records([record, dict(record, id="test.exact", cif_sha256=digest)], actor="unit-test")
                candidate = {"metadata": {"material_id": "declared"}, "structure": {"metals": ["Zn"], "cif_sha256": digest},
                             "thermal": {}}
                conflicts = []
                (exact,) = retrieve_cases(candidate, store, conflicts=conflicts)
                self.assertEqual(exact["id"], "test.exact")
                self.assertEqual(exact["similarity"]["missing_case_metals"], ["Co"])
                self.assertFalse(relevant_exact_success(exact))
                self.assertEqual(conflicts[0]["reference_metals"], ["Co", "Zn"])
                self.assertEqual(conflicts[0]["excluded_cases"], 1)
                self.assertEqual(conflicts[0]["example_case"]["sha256"], store.get("test.co")["sha256"])
                candidate["structure"] = {"metals": ["Zn", "Co"], "cif_sha256": digest}
                self.assertTrue(relevant_exact_success(retrieve_cases(candidate, store)[0]))
                candidate["structure"] = {"status": "failed"}
                self.assertEqual(len(retrieve_cases(candidate, store)), 2)
            finally:
                store.close()

    def test_different_or_unrecorded_conditions_do_not_support_the_query(self):
        digest = "a" * 64
        record = {"id": "test.confirmed", "kind": "case", "topic": "synthesis",
                  "title": "Fixture", "text": "Synthetic evidence for tests", "cif_sha256": digest,
                  "metal_nodes": ["Co"],
                  "synthesis_outcome": "success", "synthesis_conditions": {"temperature_C": 120},
                  "source": {"type": "test", "reference": "TEST-ONLY"},
                  "expert_review": {"status": "approved", "reviewer": "fixture", "reviewed_at": "fixture"}}
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "cases.sqlite")
            try:
                store.import_records([record], actor="unit-test")
                for query, scope, supports in [
                    ({}, "not_requested", True),
                    ({"temperature_C": 120}, "match_on_provided_fields", True),
                    ({"temperature_C": 130}, "different_fields", False),
                    ({"temperature_C": 120, "hold_time_min": 60}, "incomplete_fields", False),
                ]:
                    with self.subTest(query=query):
                        candidate = {"id": "candidate", "metadata": {"synthesis_conditions": query},
                                     "structure": {"cif_sha256": digest}, "thermal": {}, "synth": {},
                                     "metadata_conflicts": [], "rule_conflicts": [], "case_conflicts": [], "rules": []}
                        candidate["retrieved_cases"] = retrieve_cases(candidate, store)
                        (case,) = candidate["retrieved_cases"]
                        self.assertEqual(case["similarity"]["cif_identity"], "same_bytes")
                        self.assertEqual(case["similarity"]["condition_scope"], scope)
                        self.assertEqual(relevant_exact_success(case), supports)
                        (fact,) = [f for f in evidence_for(candidate, store) if f["kind"] == "case"]
                        self.assertEqual(fact["supports"], ["synthesis"] if supports else [])
                comparator = {"metadata": {}, "structure": {"cif_sha256": "b" * 64, "metals": ["Co"]},
                              "thermal": {}}
                (case,) = retrieve_cases(comparator, store)
                self.assertEqual(case["similarity"]["cif_identity"], "different_bytes")
                self.assertFalse(relevant_exact_success(case))
            finally:
                store.close()

    def test_exact_condition_match_is_preserved_despite_higher_ranked_other_conditions(self):
        digest = "a" * 64
        records = [{"id": f"test.{i:02d}", "kind": "case", "topic": "synthesis",
                    "title": "Fixture", "text": "Synthetic evidence", "cif_sha256": digest,
                    "synthesis_outcome": "success", "synthesis_conditions": {"temperature_C": 130 if i < 5 else 120},
                    "source": {"type": "test", "reference": "TEST-ONLY"},
                    "expert_review": {"status": "approved", "reviewer": "fixture", "reviewed_at": "fixture"}}
                   for i in range(6)]
        for row in records[:5]:
            row["material_id"] = "fixture-material"
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {"synthesis_conditions": {"temperature_C": 120},
                                          "material_id": "fixture-material"},
                             "structure": {"cif_sha256": digest}, "thermal": {}}
                found = retrieve_cases(candidate, store)
                self.assertEqual(len(found), 6)
                self.assertEqual([x["id"] for x in found if relevant_exact_success(x)], ["test.05"])
                self.assertIn("selection_reason", found[-1]["similarity"])
            finally:
                store.close()

    def test_display_limit_cannot_hide_exact_structure_contradictions(self):
        digest = "a" * 64
        records = []
        for i in range(9):
            records.append({"id": f"test.{i:02d}", "kind": "case", "topic": "synthesis", "title": "TEST ONLY",
                            "text": "Synthetic unit-test evidence, not experimental data", "cif_sha256": digest,
                            "synthesis_outcome": "failure" if i == 8 else "success",
                            "material_id": "test-material", "retrieval_scope": "same_material",
                            "source": {"type": "test", "reference": "UNIT-TEST-NOT-SCIENTIFIC-EVIDENCE"},
                            "expert_review": {"status": "draft"}})
        records[7]["expert_review"] = {"status": "approved", "reviewer": "test-only", "reviewed_at": "test-only"}
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {}, "structure": {"cif_sha256": digest}, "thermal": {}}
                found = retrieve_cases(candidate, store)
                self.assertIn("test.08", {r["id"] for r in found})
                self.assertIn("test.07", {r["id"] for r in found})
                self.assertEqual({r["record"]["synthesis_outcome"] for r in found}, {"success", "failure"})
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
