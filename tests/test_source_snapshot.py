import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mof_agent.assessment import snapshot_package_sources


class SourceCaptureTests(unittest.TestCase):
    def test_later_checkout_edits_cannot_change_captured_worker_or_its_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "checkout"; source.mkdir()
            (source / "__init__.py").write_text("")
            program = source / "worker.py"; program.write_text("print('captured')\n")
            captured = root / "run/program_source/probe_package"
            hashes = snapshot_package_sources(source, captured)
            program.write_text("raise RuntimeError('later checkout edit')\n")
            result = subprocess.run([sys.executable, "-m", "probe_package.worker"], cwd=captured.parent,
                                    capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), "captured")
            self.assertEqual(hashes["worker.py"], hashlib.sha256((captured / "worker.py").read_bytes()).hexdigest())
            self.assertNotEqual(hashes["worker.py"], hashlib.sha256(program.read_bytes()).hexdigest())
