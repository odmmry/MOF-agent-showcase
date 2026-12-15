import copy
import tempfile
import unittest
from pathlib import Path

from mof_agent.knowledge import KnowledgeStore, evaluate_rules
from mof_agent.assessment import assign_priority


def rule(identifier="test.rule", status="draft"):
    return {"id": identifier, "kind": "rule", "title": "TEST ONLY", "text": "Test rule, not scientific advice",
            "topic": "synthesis", "judgment": "risk",
            "source": {"type": "test", "reference": "UNIT-TEST-NOT-SCIENTIFIC-EVIDENCE"},
            "conditions": [{"field": "metadata.topology", "op": "eq", "value": "test"}],
            "expert_review": {"status": status, "reviewer": "test-only", "reviewed_at": "2026-11-09"}}


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = KnowledgeStore(Path(self.folder.name) / "evidence.sqlite")

    def tearDown(self):
        self.store.close()
        self.folder.cleanup()

    def test_updates_are_versioned_and_stale_writes_rejected(self):
        r = rule()
        self.store.put(r, "actor")
        r["text"] = "updated"
        self.store.put(r, "reviewer", expected_revision=1)
        with self.assertRaises(ValueError):
            self.store.put(r, "stale", expected_revision=1)
        self.assertEqual(len(self.store.history(r["id"])), 2)
        self.assertEqual(self.store.get(r["id"])["revision"], 2)

    def test_editing_approved_content_requires_new_review(self):
        record = rule(status="approved")
        original = self.store.put(record, "reviewer")
        changed = dict(record, text="edited test content")
        updated = self.store.put(changed, "editor", original["revision"])
        self.assertTrue(updated["review_reset"])
        self.assertEqual(updated["record"]["expert_review"]["status"], "draft")
        self.assertEqual(self.store.history(record["id"])[0]["record"]["expert_review"]["status"], "approved")
        reviewed = dict(changed, expert_review=dict(record["expert_review"], reviewed_at="2026-11-19"))
        final = self.store.put(reviewed, "reviewer", updated["revision"])
        self.assertEqual(final["record"]["expert_review"]["status"], "approved")
        archived = self.store.archive(record["id"], "reviewer", final["revision"])
        self.assertEqual(archived["record"]["expert_review"]["status"], "approved")

    def test_assessment_snapshot_does_not_observe_concurrent_revision(self):
        original = rule(status="approved")
        self.store.put(original, "reviewer")
        captured = self.store.snapshot()
        writer = KnowledgeStore(Path(self.folder.name) / "evidence.sqlite")
        try:
            writer.put(dict(original, text="edited test content"), "editor", 1)
            # The second initializer must keep any entries already committed.
            self.assertEqual(writer.import_records([rule("would-reseed")], "initializer", only_if_empty=True), 0)
            self.assertIsNone(writer.get("would-reseed"))
        finally:
            writer.close()
        candidate = {"metadata": {"topology": "test"}}
        latest = self.store.snapshot()
        self.assertEqual(evaluate_rules(captured, candidate)[0]["judgment"], "risk")
        self.assertEqual(evaluate_rules(latest, candidate)[0]["judgment"], "draft")
        self.assertNotEqual(captured.provenance["sha256"], latest.provenance["sha256"])

    def test_archive_is_recoverable_with_history(self):
        item = self.store.put(rule(), "actor")
        self.store.archive(item["id"], "actor", 1)
        self.assertIsNone(self.store.get(item["id"]))
        archived = self.store.get(item["id"], include_archived=True)
        restored = dict(archived["record"], active=True)
        self.store.put(restored, "actor", 2)
        self.assertIsNotNone(self.store.get(item["id"]))
        self.assertEqual(len(self.store.history(item["id"])), 3)

    def test_bad_or_conflicting_batch_import_is_atomic(self):
        bad = rule("bad")
        bad.pop("source")
        with self.assertRaises(ValueError):
            self.store.import_records([rule(), bad], "actor")
        self.assertEqual(self.store.records(), [])
        self.store.put(rule(), "actor")
        with self.assertRaises(ValueError):
            self.store.import_records([rule("new"), rule()], "actor")
        self.assertIsNone(self.store.get("new"))

    def test_draft_rule_is_advisory_missing_data_is_unknown(self):
        self.store.put(rule(), "actor")
        candidate = {"metadata": {"topology": "test"}}
        self.assertEqual(evaluate_rules(self.store, candidate)[0]["judgment"], "draft")
        self.assertEqual(evaluate_rules(self.store, {"metadata": {}})[0]["judgment"], "unknown")
        reviewed = rule(status="approved")
        self.store.put(reviewed, "reviewer", 1)
        self.assertEqual(evaluate_rules(self.store, candidate)[0]["judgment"], "risk")

    def test_unattributed_or_unreviewed_claim_cannot_appear_approved(self):
        bad = rule(status="approved")
        bad["expert_review"].pop("reviewer")
        with self.assertRaises(ValueError):
            self.store.put(bad, "actor")

    def test_research_only_reference_cannot_reenter_decisions_through_rules(self):
        record = rule(status="approved")
        record["conditions"] = [{"field": "synth.mof_pu_reference.score", "op": "gt", "value": .5}]
        self.store.put(record, "test-reviewer")
        candidate = {"synth": {"mof_pu_reference": {"status": "success", "score": .99, "ranking_eligible": False}}}
        checked = evaluate_rules(self.store, candidate)[0]
        self.assertEqual(checked["judgment"], "unknown")
        self.assertIn("research-only", checked["unavailable_reason"])
        candidate["synth"]["mof_pu_reference"]["ranking_eligible"] = True
        self.assertEqual(evaluate_rules(self.store, candidate)[0]["judgment"], "risk")

    def test_conflicted_claim_cannot_trigger_rules_about_presence_or_absence(self):
        record = rule(status="approved")
        candidate = {"metadata": {"material_id": "declared"}, "metadata_conflicts": [{"field": "material_id"}]}
        for operator, value in [("eq", "declared"), ("ne", "other"), ("exists", False)]:
            with self.subTest(operator=operator):
                record["conditions"] = [{"field": "metadata.material_id", "op": operator, "value": value}]
                record["expert_review"]["reviewed_at"] = operator
                existing = self.store.get(record["id"])
                self.store.put(record, "test-reviewer", existing["revision"] if existing else None)
                checked = evaluate_rules(self.store, candidate)[0]
                self.assertEqual(checked["judgment"], "unknown")
                self.assertEqual(checked["unavailable_fields"], ["metadata.material_id"])


if __name__ == "__main__":
    unittest.main()
