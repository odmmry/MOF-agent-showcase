import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

scripts = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, scripts)
try:
    from calibrate_pu_raw_domain import leave_identity_out_distances
    from evaluate_pu_raw_domain import gate_results
finally:
    sys.path.remove(scripts)


class RawDomainValidationTests(unittest.TestCase):
    def test_raw_and_relaxed_views_cannot_be_own_calibration_neighbors(self):
        x = np.array([[0.], [.01], [10.], [20.], [30.], [40.], [50.]])
        ids = ["a", "a", "b", "c", "d", "e", "f"]
        distances = leave_identity_out_distances(x, ids)
        self.assertAlmostEqual(distances[0, 0], 10.)
        self.assertAlmostEqual(distances[1, 0], 9.99)
        self.assertEqual(distances.shape, (7, 5))

    def test_too_few_training_identities_rejects_instead_of_using_self(self):
        with self.assertRaises(ValueError):
            leave_identity_out_distances(np.zeros((20, 2)), ["one"] * 20)

    def test_high_auc_cannot_override_zero_positive_domain_coverage(self):
        gate = {"minimum_P_scored": 100, "minimum_U_scored": 100, "minimum_P_domain_coverage": .8,
                "minimum_U_domain_coverage": .8, "minimum_P_selected_and_eligible_fraction": .8,
                "maximum_U_selected_and_eligible_fraction": .15, "new_minus_legacy_source_AUC_group_bootstrap_CI95_lower": 0.}
        report = {"coverage": {"P_scored": 423, "U_scored": 1533},
                  "augmented_domain_operation": {"P_domain_coverage_all_drawn": 0., "U_domain_coverage_all_drawn": .95,
                      "P_selected_and_eligible_all_drawn": 0., "U_selected_and_eligible_all_drawn": .05},
                  "paired_group_AUC_difference": {"CI95": [.1, .2]}}
        results = gate_results(report, gate)
        self.assertTrue(results["source_AUC_improvement"])
        self.assertFalse(results["P_domain_coverage"])
        self.assertFalse(all(results.values()))
