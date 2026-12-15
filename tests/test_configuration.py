import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mof_agent.configuration import create_config
from mof_agent.assessment import read_config, assess_candidates


class ConfigurationTests(unittest.TestCase):
    def test_invalid_timeouts_are_rejected_before_any_worker_can_start(self):
        root = Path(__file__).resolve().parents[1]
        for bad in [0, -1, True, float("nan"), 1.5, "1800"]:
            with self.subTest(timeout=bad), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                create_config(root, path, offline=True)
                config = json.loads(path.read_text()); config["worker_timeout_seconds"] = bad
                path.write_text(json.dumps(config))
                output = Path(folder) / "assessment"
                with patch("subprocess.Popen", side_effect=AssertionError("Worker must not start")):
                    with self.assertRaises(ValueError):
                        assess_candidates([], path, output, no_llm=True)
                self.assertFalse(output.exists())

    def test_invalid_worker_counts_and_llm_controls_are_rejected(self):
        root = Path(__file__).resolve().parents[1]
        for section, field, bad in [("synth", "bag", True), ("synth", "bag", 0), ("synth", "bag", 101),
                                    ("llm", "timeout_seconds", -1), ("llm", "max_completion_tokens", 0),
                                    ("llm", "response_format", "unknown"), ("llm", "response_format", []),
                                    ("llm", "mode", {}), ("synth", "graph_policy", []), ("thermal", "python", [])]:
            with self.subTest(field=field, bad=bad), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "config.json"
                create_config(root, path, offline=True)
                config = json.loads(path.read_text()); config[section][field] = bad
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    read_config(path)
    def test_new_config_outside_checkout_resolves_paths_and_preserves_venv_interpreters(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="mof config space ") as folder:
            output = Path(folder) / "nested/config.json"
            result = create_config(root, output, offline=True, thermal_runtime="outputs/thermal-runtime-native-v1")
            config = read_config(output)
            self.assertEqual(config["project_root"], str(root))
            self.assertEqual(config["synth"]["python"], str(root / ".venv/bin/python"))
            self.assertEqual(config["llm"]["mode"], "off")
            self.assertNotIn("enhancement", config["thermal"])
            self.assertNotIn("pu_reference", config["synth"])
            self.assertFalse(result["runtime_validated"])
            self.assertFalse(result["endpoint_contacted"])

    def test_existing_config_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local.json"
            path.write_text("existing settings")
            with self.assertRaises(FileExistsError):
                create_config(Path(__file__).resolve().parents[1], path)
            self.assertEqual(path.read_text(), "existing settings")
            missing = Path(folder) / "missing.json"
            link = Path(folder) / "linked.json"
            link.symlink_to(missing)
            with self.assertRaises(FileExistsError):
                create_config(Path(__file__).resolve().parents[1], link)
            self.assertFalse(missing.exists())

    def test_optional_features_are_explicit_and_no_credentials_are_written(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "local.json"
            create_config(Path(__file__).resolve().parents[1], path, thermal_enhancement="outputs/enhancement",
                          structure_python="outputs/structure/bin/python", response_format="text")
            config = json.loads(path.read_text())
            self.assertTrue(config["structure_checks"]["enabled"])
            self.assertEqual(config["thermal"]["enhancement"], "outputs/enhancement")
            self.assertEqual(config["llm"]["mode"], "required")
            self.assertEqual(config["llm"]["response_format"], "text")
            self.assertNotIn("API_KEY", path.read_text())

    def test_incomplete_checkout_is_rejected_without_writing_config(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "local.json"
            with self.assertRaises(ValueError):
                create_config(folder, output)
            self.assertFalse(output.exists())
