"""CLI input collection must not silently discard candidates."""
import contextlib
import io
import unittest
from unittest.mock import patch

from mof_agent.cli import main


class CliInputTests(unittest.TestCase):
    def test_repeated_input_options_preserve_all_candidates(self):
        result = {"status": "success", "candidates": [], "failed_candidates": []}
        with patch("sys.argv", ["mof-agent", "assess", "--input", "a.cif", "b.cif",
                                "--input", "c.cif", "--output", "unused"]), \
                patch("mof_agent.assessment.assess_candidates", return_value=result) as assess, \
                patch("mof_agent.bundle.file_sha256", return_value="a" * 64), \
                contextlib.redirect_stdout(io.StringIO()):
            main()
        self.assertEqual(assess.call_args.args[0], ["a.cif", "b.cif", "c.cif"])
