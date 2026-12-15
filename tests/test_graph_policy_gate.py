import contextlib
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("fixture_gate", Path(__file__).resolve().parents[1] / "scripts/check_synth_fixture_results.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class GraphPolicyGateTests(unittest.TestCase):
    def test_stable_profile_cannot_bypass_strict_gate_with_diagnostic_flag(self):
        with patch("sys.argv", ["check", "--predictions", "unused.json", "--graph-policy", "stable-v1", "--diagnose-only"]), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                gate.main()
        self.assertEqual(exc.exception.code, 2)
