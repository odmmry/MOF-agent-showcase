import unittest

from scripts.audit_provider_calibration import partition_evaluation, stricter_cutoff


class ProviderCalibrationTests(unittest.TestCase):
    def test_cutoff_preserves_original_floor_and_rejects_ties_at_cap(self):
        cutoff = stricter_cutoff(.1, [.9, .9, .4], drawn=10)
        self.assertGreater(cutoff, .9)
        self.assertEqual(stricter_cutoff(.95, [.9, .9, .4], drawn=10), .95)
        self.assertEqual(stricter_cutoff(.1, [.9], drawn=10), .1)

    def test_reported_structure_sharing_a_calibration_group_cannot_enter_test(self):
        rows = [
            dict(id="unavailable-U", group_id="local", observed_label=0, status="failed"),
            dict(id="related-P", group_id="local", observed_label=1, status="success"),
            dict(id="other-P", group_id="other", observed_label=1, status="success"),
            dict(id="other-U", group_id="other", observed_label=0, status="success"),
        ]
        calibration, evaluation = partition_evaluation(rows, {"local"})
        self.assertEqual([r["id"] for r in calibration], ["unavailable-U"])
        self.assertEqual({r["id"] for r in evaluation}, {"other-P", "other-U"})
