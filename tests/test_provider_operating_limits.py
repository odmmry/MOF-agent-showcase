import unittest

from scripts.audit_provider_operating_limits import minimum_budget_cutoff, operating_limits


class ProviderOperatingLimitsTests(unittest.TestCase):
    def test_joint_limits_keep_failed_draws_and_respect_ties_and_each_source(self):
        drawn = {"P": 3, "U": 4, "new": 2, "old": 2}
        gates = {"minimum_P_domain_coverage": 0.6, "minimum_U_domain_coverage": 0.75,
                 "minimum_P_selected_and_eligible_fraction": 0.6,
                 "maximum_U_selected_and_eligible_fraction": 0.5,
                 "each_heldout_U_provider_maximum_selected_and_eligible_fraction": 0.5}
        rows = [(1, 0.9, ("P",)), (1, 0.85, ("P",)),
                (1, 0.8, ("U", "new")), (2, 0.8, ("U", "new")),
                (2, 0.1, ("U", "old"))]
        result = operating_limits(rows, drawn, gates, 1, 0.2)
        self.assertEqual(result["minimum_eligible"], {"P": 2, "U": 3})
        self.assertEqual(result["frozen"]["eligible"]["U"], 1)
        self.assertEqual(result["qualifying_boundaries_with_frozen_score_cutoff"], 0)
        self.assertEqual(result["qualifying_boundaries_with_joint_cutoffs"], 1)
        joint = result["lowest_coverage_qualifying_domain_with_joint_cutoffs"]
        self.assertGreater(joint["score_cutoff"], 0.8)
        self.assertEqual(joint["selected"], {"P": 2, "U": 0, "new": 0, "old": 0})
        self.assertGreater(minimum_budget_cutoff({"new": [1.0, 1.0]}, {"new": 1}), 1)
