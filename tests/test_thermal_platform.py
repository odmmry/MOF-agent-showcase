import copy
import unittest

from scripts.check_thermal_platform import descriptor_checks


class ThermalPlatformGateTests(unittest.TestCase):
    def fixture(self):
        reference = {"records": [{"name": "TEST-ONLY", "cif_sha256": "a" * 64,
                                  "features": {"R": 1., "G": 2.}, "geometry_fields": ["G"], "ANN_temperature_C": 300.}],
                     "feature_names": ["R", "G"], "training_scales": {"R": 1., "G": 10.}}
        actual = [{"name": "TEST-ONLY", "cif_sha256": "a" * 64, "status": "success", "feature_count": 2,
                   "matched_features": 2, "features": {"R": 1., "G": 2.}, "imputed_features": [], "thermal_stability_C": 300.}]
        gates = {"features_per_candidate": 2, "RAC_max_absolute_difference": 1e-8, "geometry_max_training_standard_deviations": .2}
        return actual, reference, gates

    def test_failed_or_incomplete_candidate_cannot_pass_parity(self):
        for mutation in [{"status": "failed"}, {"imputed_features": ["R"]}, {"cif_sha256": "b" * 64},
                         {"features": {"G": 2.}}, {"thermal_stability_C": float("nan")}]:
            with self.subTest(mutation=mutation):
                actual, reference, gates = self.fixture()
                actual[0].update(copy.deepcopy(mutation))
                rows, failures = descriptor_checks(actual, reference, gates)
                self.assertTrue(failures)
                self.assertEqual(rows[0]["status"], "failed")

    def test_frozen_numeric_gates_reject_rac_and_geometry_drift(self):
        actual, reference, gates = self.fixture()
        actual[0]["features"] = {"R": 1.001, "G": 5.}
        rows, failures = descriptor_checks(actual, reference, gates)
        self.assertEqual(len(failures), 2)
        self.assertAlmostEqual(rows[0]["geometry_max_training_standard_deviations"], .3)

    def test_unmodified_fixture_passes_without_using_property_labels(self):
        actual, reference, gates = self.fixture()
        rows, failures = descriptor_checks(actual, reference, gates)
        self.assertEqual(failures, [])
        self.assertEqual(rows[0]["status"], "success")
        self.assertEqual(rows[0]["raw_CIF_ANN_temperature_delta_C"], 0.)
