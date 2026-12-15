import unittest
import numpy as np

from scripts.provider_pu_methods import balanced_provider_group_weights, provider_budget_threshold


def row(cid, label, provider, group, split="train"):
    return dict(id=cid, observed_label=label, source_provider=provider, group_id=group, split=split)


class ProviderMethodsTests(unittest.TestCase):
    def test_two_extraction_aliases_do_not_invent_an_extra_provider(self):
        records = [row("a", 1, "core2019", "a"), row("b", 1, "core2019", "b"),
                   row("c", 1, "CoRE", "c"), row("u", 0, "hmof", "u")]
        weights = balanced_provider_group_weights(records) / len(records)
        np.testing.assert_allclose(weights[:3], [1 / 6] * 3, rtol=1e-12)
        self.assertAlmostEqual(float(weights[3]), .5)

    def test_large_group_and_provider_do_not_dominate_class_share(self):
        records = [row("a", 1, "P-one", "large"), row("b", 1, "P-one", "large"),
                   row("c", 1, "P-one", "small"), row("d", 1, "P-two", "other"), row("u", 0, "U-one", "single")]
        weights = balanced_provider_group_weights(records) / len(records)
        self.assertAlmostEqual(float(weights[:4].sum()), .5)
        self.assertAlmostEqual(float(weights[:3].sum()), .25)
        self.assertAlmostEqual(float(weights[:2].sum()), float(weights[2]))
        self.assertAlmostEqual(float(weights[3]), .25)
        self.assertAlmostEqual(float(weights[4]), .5)

    def test_small_high_scoring_provider_controls_cutoff_despite_pooled_budget(self):
        records = [row(str(i), 0, "large-low", str(i), "validation") for i in range(100)]
        records += [row("rare-a", 0, "rare-high", "r", "validation"), row("rare-b", 0, "rare-high", "r", "validation"),
                    row("positive", 1, "P", "p", "validation")]
        cutoff, report = provider_budget_threshold(records, [.01] * 100 + [.9, .9, .95])
        self.assertGreater(cutoff, .9)
        self.assertLess(cutoff, .95)
        self.assertEqual(report["rare-high"]["global_selected"], 0)
        self.assertFalse(report["rare-high"]["statistical_guarantee"])

    def test_holdout_rows_rejected_by_training_and_calibration(self):
        with self.assertRaisesRegex(ValueError, "Wrong development partition"):
            balanced_provider_group_weights([row("test", 1, "P", "g", "test")])
        with self.assertRaisesRegex(ValueError, "Wrong development partition"):
            provider_budget_threshold([row("test", 0, "U", "g", "test")], [.5])

    def test_nonfinite_validation_scores_rejected(self):
        records = [row("v", 0, "U", "g", "validation")]
        with self.assertRaisesRegex(ValueError, "Finite source scores"):
            provider_budget_threshold(records, [np.nan])


if __name__ == "__main__":
    unittest.main()
