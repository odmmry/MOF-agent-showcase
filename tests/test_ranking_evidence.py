import unittest

from scripts.audit_ranking_evidence import audit, project, replay


class RankingEvidenceTests(unittest.TestCase):
    def test_case_and_rule_replays_recompute_shared_priority_and_peer_groups(self):
        shared = {"structure": {"status": "success", "ordered": True, "metals": ["Zn"],
                                "has_carbon": True, "has_atomic_overlap": False, "overlap_check": "completed"},
                  "synth": {"status": "success", "CLscore": 0.5}, "thermal": {"status": "success"},
                  "rules": [], "retrieved_cases": []}
        case = {"id": "case", "record": {"topic": "synthesis", "synthesis_outcome": "success",
                                         "expert_review": {"status": "approved"}},
                "similarity": {"exact_cif_hash": True}}
        rules = [{"id": "risk", "topic": "synthesis", "judgment": "risk"}]
        rows = [dict(shared, id="a", retrieved_cases=[case], rules=rules),
                dict(shared, id="b")]
        full = replay(rows, None, rules=True, cases=True)
        result = audit(full)
        self.assertEqual(result, audit([project(row) for row in full]))
        contrasts = result["comparisons"]
        self.assertEqual(contrasts["rules_over_baseline"]["pairwise_order_reversals"], 1)
        self.assertEqual(contrasts["cases_over_baseline"]["pairwise_order_reversals"], 0)
        self.assertEqual(contrasts["cases_over_baseline"]["grade_changes"], 1)
        self.assertEqual(contrasts["cases_in_presence_of_rules"]["grade_changes"], 0)
        self.assertTrue(contrasts["rules_over_baseline"]["changed_priorities"][1]["peer_group_changed"])
        full[0]["priority"]["rank"] = 3
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            audit(full)
