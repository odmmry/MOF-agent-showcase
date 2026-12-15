import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mof_agent.distance import annotate, load_model, predict, score


class DistanceTest(unittest.TestCase):
    def setUp(self):
        self.model = load_model(Path(__file__).resolve().parents[1])

    def test_fixed_scorer(self):
        self.assertEqual(len(self.model["trees"]), 400)
        self.assertAlmostEqual(score(self.model, [0] * 82), 0.9777295807600236)
        with self.assertRaises(ValueError):
            score(self.model, [float("nan")] * 82)

    def test_source_binding(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cif = folder / "pu-normalized.cif"
            cif.write_bytes(b"fixture")
            digest = hashlib.sha256(cif.read_bytes()).hexdigest()
            ref = dict(status="success", input_graph_policy="stable-v1", normalized_cif_sha256=digest)
            values = [i/100 for i in range(82)]
            data = dict(graph_policy="stable-v1", cif_sha256=digest,
                        features=values[::-1], feature_names=self.model["names"][::-1])
            (folder / "pu-features.json").write_text(json.dumps(data))
            result = predict(self.model, folder, ref)
            self.assertFalse(result["ranking_eligible"])
            self.assertEqual(result["score"], score(self.model, values))
            cif.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                predict(self.model, folder, ref)

    def test_missing_artifact_retains_priority(self):
        with TemporaryDirectory() as tmp:
            candidates = [dict(priority=dict(grade=g)) for g in ("C", "D")]
            annotate(candidates, tmp, Path(tmp))
            self.assertEqual([r["distance_diagnostic"]["status"] for r in candidates], ["failed","not_run"])
            self.assertEqual([r["priority"]["grade"] for r in candidates], ["C","D"])
