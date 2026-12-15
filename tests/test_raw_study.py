import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression


script = Path(__file__).resolve().parents[1] / "scripts/benchmark_pu_raw_multisource.py"
spec = importlib.util.spec_from_file_location("raw_study", script)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class RawStudyContracts(unittest.TestCase):
    def test_incomplete_nonfinite_and_contradictory_ensembles_are_rejected(self):
        valid = {"bag": 100, "model_scores": [.5] * 100, "CLscore": .5, "ensemble_std": 0.}
        np.testing.assert_array_equal(study.scalar_ensemble(valid), [.5, 0.])
        for changes in [{"model_scores": [.5] * 99}, {"model_scores": [.5] * 99 + [float("nan")]},
                        {"CLscore": float("nan")}, {"CLscore": .7}, {"ensemble_std": .1}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                study.scalar_ensemble(dict(valid, **changes))

    def test_runtime_scalar_aggregation_precedes_quantization(self):
        # The saved batch aggregate can sit on the opposite side of a five-
        # decimal boundary. Preserve it, but use all actual scalar outputs.
        row = {"bag": 100, "model_scores": [.5] * 99 + [.500501],
               "CLscore": .50000497, "ensemble_std": np.std([.5] * 99 + [.500501])}
        original = copy.deepcopy(row)
        result = study.scalar_ensemble(row)
        self.assertAlmostEqual(result[0], .50000501)
        self.assertEqual(float(np.round(result[0], 5)), .50001)
        self.assertEqual(row, original)

    def test_existing_reference_keeps_its_distinct_float32_input_convention(self):
        values = [.5] * 99 + [.5004999]
        row = {"bag": 100, "model_scores": values, "CLscore": float(np.mean(values)), "ensemble_std": float(np.std(values))}
        legacy = study.scalar_ensemble(row)
        reference = study.reference_ensemble(row)
        self.assertNotEqual(float(legacy[0]), float(reference[0]))
        np.testing.assert_array_equal(reference, [float(np.asarray(values, dtype=np.float32).mean()),
                                                  float(np.asarray(values, dtype=np.float32).std())])

    def test_numeric_export_matches_fit_and_rejects_broken_scale(self):
        x = np.array([[0., 1.], [1., 1.], [2., 1.], [3., 1.], [4., 1.], [5., 1.]])
        y = np.array([0, 0, 0, 1, 1, 1])
        parameters = {"C": 1., "class_weight": "balanced", "max_iter": 2000, "solver": "lbfgs", "random_state": 20261115}
        numeric, checks = study.fit_numeric(x, y, parameters)
        fitted = LogisticRegression(**parameters).fit((x - [2.5, 1.]) / [np.std(x[:, 0]), 1.], y)
        np.testing.assert_allclose(study.numeric_predict(json.loads(json.dumps(numeric)), x),
                                   fitted.predict_proba((x - [2.5, 1.]) / [np.std(x[:, 0]), 1.])[:, 1], atol=1e-12)
        self.assertLessEqual(checks["training_export_max_difference"], 1e-12)
        with self.assertRaises(ValueError):
            study.numeric_predict(dict(numeric, scale=[0., 1.]), x)

    def test_pinned_hash_does_not_allow_holdout_to_be_called_development(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps({"role": "holdout", "records": [{"split": "test"}]}))
            with self.assertRaisesRegex(ValueError, "Wrong data role"):
                study.checked_manifest(path, study.sha(path), "development")

    def test_operating_threshold_tamper_is_rejected_by_pre_holdout_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = ["frozen_fit.json", "models.json", "domain.npz", "request.json"]
            for name in names:
                (root / name).write_bytes(b"TEST-ONLY-NOT-A-MODEL")
            record = {"resources_sha256": {name: study.sha(root / name) for name in names}}
            study.check_recorded_resources(root, record)
            (root / "frozen_fit.json").write_text('{"thresholds": {"primary": 0}}')
            with self.assertRaisesRegex(ValueError, "frozen_fit.json"):
                study.check_recorded_resources(root, record)

    def test_auc_gain_alone_cannot_pass_low_coverage(self):
        protocol = json.loads((script.parents[1] / "configs/pu_raw_multisource_v4.json").read_text())
        report = {"coverage": {"P_scored": 517, "U_scored": 422},
                  "primary_operation": {"P_domain_coverage_all_drawn": .72, "U_domain_coverage_all_drawn": .99,
                    "P_selected_and_eligible_all_drawn": .71, "U_selected_and_eligible_all_drawn": .1},
                  "paired_group_AUC_difference": {"groups": 277, "CI95": [.1, .2]}}
        gates = study.gate_results(report, protocol["deployment_gates"])
        self.assertTrue(gates["source_AUC_improvement"])
        self.assertFalse(gates["P_domain_coverage"])
        self.assertFalse(all(gates.values()))


if __name__ == "__main__":
    unittest.main()
