import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.cache_pu_provider import reusable_record, ReuseIntegrityError


class ProviderCacheTests(unittest.TestCase):
    def test_reuse_requires_same_source_and_normalized_bytes_and_intact_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["graphs", "normalized-cifs"]:
                (root / name).mkdir()
            graph, normalized = b"TEST GRAPH ONLY", b"TEST NORMALIZED CIF ONLY"
            (root / "graphs/candidate.pickle").write_bytes(graph)
            (root / "normalized-cifs/candidate.cif").write_bytes(normalized)
            normalized_sha = hashlib.sha256(normalized).hexdigest()
            feature = dict(id="candidate", status="success", cif_sha256="exact-input-sha", tool_cif_sha256=normalized_sha,
                           graph_sha256=hashlib.sha256(graph).hexdigest(), features=[0.] * 268)
            prediction = dict(id="candidate", bag=100, model_scores=[.5] * 100, CLscore=.5, ensemble_std=0.)
            cache = dict(root=root, features={"candidate": feature}, scores={"candidate": prediction})
            source = dict(id="candidate", cif_sha256="exact-input-sha")
            actual = reusable_record(source, normalized_sha, cache)
            self.assertEqual(actual, (feature, prediction))
            self.assertIsNot(actual[0], feature)
            self.assertIsNone(reusable_record(dict(source, cif_sha256="different-source"), normalized_sha, cache))
            self.assertIsNone(reusable_record(source, "different-normalized-cif", cache))
            (root / "graphs/candidate.pickle").write_bytes(b"changed")
            with self.assertRaisesRegex(ReuseIntegrityError, "graph changed"):
                reusable_record(source, normalized_sha, cache)

    def test_holdout_cache_entry_requires_frozen_fit_before_any_model_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(dict(partition_role="holdout")))
            script = Path(__file__).resolve().parents[1] / "scripts/cache_pu_provider.py"
            result = subprocess.run([sys.executable, str(script), "--data", str(root), "--runtime", str(root), "--output", str(root / "new")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Holdout model cache requires pre-holdout frozen fit", result.stderr)
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
