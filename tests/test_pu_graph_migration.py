"""A new cache policy must not silently enter the historical model search."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PuGraphPolicyBoundaryTests(unittest.TestCase):
    def test_historical_search_rejects_stable_cache_before_creating_output(self):
        script = Path(__file__).resolve().parents[1] / "scripts/benchmark_mof_pu.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ["data", "cache"]:
                (root / name).mkdir()
            (root / "protocol.json").write_text('{}\n')
            (root / "data/manifest.json").write_text('{"records": []}\n')
            (root / "cache/features.json").write_text(json.dumps({"graph_policy": "stable-v1"}))
            (root / "cache/legacy_predictions.json").write_text(json.dumps({"graph_policy": "stable-v1"}))
            process = subprocess.run([sys.executable, str(script), "--data", str(root / "data"),
                "--features", str(root / "cache"), "--protocol", str(root / "protocol.json"),
                "--output", str(root / "must-not-exist")], capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("separate fixed protocol", process.stderr)
            self.assertFalse((root / "must-not-exist").exists())
