from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from mof_agent.assessment import run_worker


class WorkerCheckpointTests(unittest.TestCase):
    def test_exception_after_start_terminates_the_real_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); inputs = root / "inputs"; inputs.mkdir()
            worker = root / "sleeping-worker"
            worker.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n")
            worker.chmod(0o755)
            real_popen, processes = subprocess.Popen, []
            def start(*args, **kwargs):
                process = real_popen(*args, **kwargs)
                processes.append(process)
                return process
            # Bypass read_config to exercise cleanup even for a direct caller's
            # malformed timeout, which raises after Popen has returned.
            with patch("mof_agent.assessment.subprocess.Popen", side_effect=start):
                result, trace = run_worker("synth", {"project_root": str(root), "worker_timeout_seconds": "invalid",
                                                    "synth": {"python": str(worker), "runtime": str(root / "runtime")}}, inputs, root)
            self.assertEqual(result, {})
            self.assertEqual(trace["status"], "failed")
            self.assertIsNotNone(processes[0].poll())

    def test_timeout_retains_completed_candidates_and_marks_trace_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); inputs = root / "inputs"; inputs.mkdir()
            (inputs / "c0001.cif").write_text("fixture")
            worker = root / "checkpoint-worker"
            worker.write_text('''#!/usr/bin/env python3
import json, pathlib, sys, time
out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1]); out.mkdir()
(out / 'predictions.json').write_text(json.dumps([{'name':'c0001', 'status':'success'}]))
time.sleep(30)
''')
            worker.chmod(0o755)
            real_popen = subprocess.Popen
            def ready_worker(*args, **kwargs):
                process = real_popen(*args, **kwargs)
                deadline = time.monotonic() + 5
                while not (root / "synth/predictions.json").exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.01)
                return process
            # Test timeout *after* a real checkpoint. Interpreter startup speed
            # is unrelated to this contract and must not make it flaky.
            with patch("mof_agent.assessment.subprocess.Popen", side_effect=ready_worker):
                result, trace = run_worker("synth", {"project_root": str(root), "worker_timeout_seconds": 1,
                                                    "synth": {"python": str(worker), "runtime": str(root / "runtime")}}, inputs, root)
            self.assertIn("c0001", result, str(trace) + " " + (root / "synth.log").read_text())
            self.assertEqual(result["c0001"]["status"], "success")
            self.assertEqual(trace["status"], "partial")
            self.assertIn("time limit", trace["error"])
