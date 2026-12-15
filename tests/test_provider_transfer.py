import unittest

from scripts.diagnose_provider_transfer import count_results, fold_rows


class ProviderTransferTests(unittest.TestCase):
    def test_failed_held_rows_and_validation_p_both_remove_entire_groups(self):
        def row(identity, group, split, label, provider, status="success"):
            return dict(id=identity, group_id=group, split=split, observed_label=label,
                        source_provider=provider, status=status)

        rows = [
            row("failed-U", "shared-holdout", "train", 0, "held", "failed"),
            row("related-train", "shared-holdout", "train", 1, "reported"),
            row("known-P", "shared-validation", "validation", 1, "reported"),
            row("related-calibration", "shared-validation", "validation", 0, "known"),
            row("train-ok", "independent-train", "train", 0, "known"),
            row("calibration-ok", "independent-calibration", "validation", 0, "known"),
        ]
        train, calibration, evaluation = fold_rows(rows, "held")
        self.assertEqual([r["id"] for r in train], ["train-ok"])
        self.assertEqual([r["id"] for r in calibration], ["calibration-ok"])
        self.assertEqual({r["id"] for r in evaluation}, {"failed-U", "known-P"})

    def test_unscored_u_stays_in_coverage_denominator(self):
        rows = [dict(id="failed-U", observed_label=0), dict(id="scored-U", observed_label=0),
                dict(id="scored-P", observed_label=1)]
        predictions = [dict(id="scored-U", observed_label=0, score=.8),
                       dict(id="scored-P", observed_label=1, score=.5)]
        result = count_results(rows, predictions, {"scored-U": .4, "scored-P": .6}, .8, .4)
        self.assertEqual(result["U"]["selected_and_domain_fraction"], .5)
        self.assertEqual(result["U"]["domain_fraction"], .5)
        self.assertEqual(result["P"]["selected_and_domain_fraction"], 0)
