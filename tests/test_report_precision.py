import unittest

from mof_agent.report import source_score, score, reference_label


class ReportPrecisionTests(unittest.TestCase):
    def test_observed_extreme_source_scores_keep_nonzero_distance_from_endpoints(self):
        self.assertEqual(source_score(.9999872239774589), "0.99998722")
        self.assertEqual(source_score(1.0479983240727602e-7), "1.0479983e-07")
        self.assertTrue(source_score(.999999999926518).startswith("1 - "))
        self.assertEqual(source_score(None), "未知")
        self.assertEqual(source_score(.6255402629077434), "0.6255")
        self.assertEqual(score(1., 2), "1.00")
        self.assertIn("域外，不用于排序", reference_label(dict(status="success", score=1e-7, applicability_domain=dict(out_of_domain=True))))


if __name__ == "__main__":
    unittest.main()
