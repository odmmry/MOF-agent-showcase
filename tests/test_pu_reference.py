import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_reference import PuReference


class PuReferenceTests(unittest.TestCase):
    def artifact(self, folder, diagnostic=False):
        root = Path(folder)
        names = ["atom_mean_0", "mass_density"]
        np.savez_compressed(root / "domain.npz", mean=np.zeros(2), scale=np.ones(2), train_scaled=np.zeros((6, 2)))
        meta = {"schema_version": 1, "diagnostic_only": diagnostic, "experimental_probability": False,
                "base_feature_names": names, "base_feature_schema_sha256": feature_schema_hash(names),
                "model_feature_names": names, "include_legacy_features": False,
                "model_type": "logistic", "legacy_weight": .25, "domain_threshold": 2.,
                "logistic": {"mean": [0., 0.], "scale": [1., 1.], "coef": [1., -1.], "intercept": 0.},
                "resources_sha256": {"domain.npz": hashlib.sha256((root / "domain.npz").read_bytes()).hexdigest()},
                "manifest_sha256": "fixture", "validation_scope": "fixture only", "limitations": ["Not an experimental probability"]}
        (root / "metadata.json").write_text(json.dumps(meta))
        return names

    def test_numeric_logistic_export_and_blend(self):
        with tempfile.TemporaryDirectory() as folder:
            names = self.artifact(folder)
            result = PuReference(folder).predict([1., 0.], names, .2, .1)
            self.assertAlmostEqual(result["score"], .75 / (1 + np.exp(-1)) + .25 * .2)
            self.assertEqual(result["metadata_sha256"], hashlib.sha256((Path(folder) / "metadata.json").read_bytes()).hexdigest())

    def test_malformed_numeric_models_reject_at_load(self):
        for field, value in [("scale", [0., 1.]), ("mean", [0.]), ("coef", [1., float("nan")]), ("intercept", True)]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                self.artifact(folder)
                path = Path(folder) / "metadata.json"
                meta = json.loads(path.read_text()); meta["logistic"][field] = value
                path.write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    PuReference(folder)

    def test_diagnostic_artifact_cannot_be_deployed_implicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            self.artifact(folder, diagnostic=True)
            with self.assertRaises(ValueError):
                PuReference(folder)
            PuReference(folder, allow_diagnostic=True)

    def test_changed_resource_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            self.artifact(folder)
            (Path(folder) / "domain.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                PuReference(folder)

    def test_far_descriptors_flag_extrapolation(self):
        with tempfile.TemporaryDirectory() as folder:
            names = self.artifact(folder)
            result = PuReference(folder).predict([100., 100.], names, .2, .1)
            self.assertTrue(result["applicability_domain"]["out_of_domain"])

    def test_extreme_finite_descriptors_do_not_emit_infinite_domain_values(self):
        with tempfile.TemporaryDirectory() as folder:
            names = self.artifact(folder)
            with self.assertRaises(ValueError):
                PuReference(folder).predict([1e308, 1e308], names, .2, .1)

    def test_legacy_model_inputs_follow_declared_numeric_quantization(self):
        with tempfile.TemporaryDirectory() as folder:
            names = self.artifact(folder)
            root = Path(folder)
            meta = json.loads((root / "metadata.json").read_text())
            np.savez_compressed(root / "domain.npz", mean=np.zeros(4), scale=np.ones(4), train_scaled=np.zeros((6, 4)))
            meta.update(include_legacy_features=True, legacy_feature_decimal_places=5, legacy_weight=0.,
                        model_feature_names=names + ["legacy_CLscore", "legacy_ensemble_std"],
                        logistic={"mean": [0.] * 4, "scale": [1.] * 4, "coef": [0., 0., 1., 0.], "intercept": 0.})
            meta["resources_sha256"]["domain.npz"] = hashlib.sha256((root / "domain.npz").read_bytes()).hexdigest()
            (root / "metadata.json").write_text(json.dumps(meta))
            score = PuReference(root).predict([0., 0.], names, .200004, .100004)["score"]
            self.assertAlmostEqual(score, 1 / (1 + np.exp(-.2)), places=12)
