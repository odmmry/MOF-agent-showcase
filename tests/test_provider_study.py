import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import benchmark_pu_provider as study


class ProviderStudyTests(unittest.TestCase):
    def test_pinned_manifest_still_rejects_wrong_role_and_mixed_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            value = dict(partition_role="holdout", protocol_sha256="data", preparation_sufficient=True,
                         records=[dict(id="heldout", partition_role="holdout", split="test")])
            path.write_text(json.dumps(value))
            config = dict(development_manifest_sha256=study.sha(path), data_protocol_sha256="data")
            with self.assertRaisesRegex(ValueError, "Wrong V5 role"):
                study.checked_manifest(path, config, "development")

    def test_one_new_provider_over_budget_cannot_hide_behind_aggregate(self):
        report = dict(coverage=dict(P_scored=759, U_scored=471),
            primary_operation=dict(P_eligible_all_drawn=.9, U_eligible_all_drawn=.95, P_selected_and_eligible_all_drawn=.85, U_selected_and_eligible_all_drawn=.14),
            paired_group_AUC_difference={key: dict(groups=479, CI95=[.01, .05]) for key in ["fixed_DFT_reference", "fixed_V4_reference"]},
            heldout_U_providers={"ARC-DB7": dict(scored=301, selected_and_eligible_all_drawn=.1), "ARC-DB15": dict(scored=170, selected_and_eligible_all_drawn=.2)})
        gates = json.loads((study.ROOT / "configs/pu_raw_provider_v5.json").read_text())["deployment_gates"]
        result = study.gate_results(report, gates)
        self.assertTrue(result["U_selected_eligible"])
        self.assertFalse(result["ARC-DB15_U_budget"])
        self.assertFalse(all(result.values()))

    def test_native_export_roundtrip_and_corruption_guard(self):
        from catboost import CatBoostClassifier
        matrix = np.array([[0., 4.], [0., 5.], [1., 4.], [1., 5.]])
        labels = np.array([0, 0, 1, 1])
        mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = CatBoostClassifier(iterations=3, depth=2, random_seed=20261116, thread_count=1, verbose=False, allow_writing_files=False)
            model.fit((matrix - mean) / scale, labels)
            model.save_model(str(root / "fixture.cbm"))
            metadata = dict(kind="catboost", file="fixture.cbm", file_sha256=study.sha(root / "fixture.cbm"), mean=mean.tolist(), scale=scale.tolist(), feature_indices=[0, 1])
            np.testing.assert_allclose(study.predict_head(root, metadata, matrix), model.predict_proba((matrix - mean) / scale)[:, 1], atol=1e-12)
            bad = copy.deepcopy(metadata)
            bad["scale"][0] = 0
            with self.assertRaisesRegex(ValueError, "Invalid input transform"):
                study.predict_head(root, bad, matrix)
            with (root / "fixture.cbm").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "changed native model"):
                study.predict_head(root, metadata, matrix)

    def test_group_bootstrap_pairs_identical_comparators(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([.8, .2, .3, .7])
        result = study.paired_bootstrap(labels, scores, {"same": scores.copy()}, np.array(["a", "a", "b", "b"]), 42, 30)
        self.assertEqual(result["same"]["valid"], 30)
        self.assertEqual(result["same"]["CI95"], [0., 0.])


if __name__ == "__main__":
    unittest.main()
