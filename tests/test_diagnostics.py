import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mof_agent.diagnostics import diagnose


class DiagnosticsTests(unittest.TestCase):
    def test_explicit_offline_probe_skips_credentials_without_editing_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.config(folder)
            config = json.loads(path.read_text()); config["llm"] = {"mode": "required"}
            path.write_text(json.dumps(config))
            original = path.read_bytes()
            with patch.dict("os.environ", {}, clear=True):
                result = diagnose(path, no_llm=True)
            llm = result["checks"][-1]
            self.assertEqual(llm["status"], "success")
            self.assertFalse(llm["credentials_present"])
            self.assertEqual(result["configuration_overrides"], {"llm.mode": "off"})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(result["status"], "failed")  # Missing scientific workers remain failures.
    def config(self, folder):
        path = Path(folder) / "config.json"
        path.write_text(json.dumps({"project_root": ".", "synth": {"python": "missing-python", "runtime": "missing-runtime"},
                                    "thermal": {"python": "missing-python", "runtime": "missing-runtime"},
                                    "knowledge_database": "unused.sqlite", "llm": {"mode": "off"}}))
        return path

    def test_missing_interpreters_are_reported_independently_without_creating_knowledge_db(self):
        with tempfile.TemporaryDirectory() as folder:
            result = diagnose(self.config(folder))
            self.assertEqual(result["status"], "failed")
            self.assertEqual([c["name"] for c in result["checks"] if c["status"] == "failed"], ["synth", "thermal"])
            self.assertFalse((Path(folder) / "unused.sqlite").exists())

    def test_credential_check_does_not_expose_secrets_or_contact_endpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.config(folder)
            config = json.loads(path.read_text()); config["llm"]["mode"] = "required"
            path.write_text(json.dumps(config))
            with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-secret", "OPENAI_MODEL_ID": "fixture-model", "OPENAI_BASE_URL": "https://fixture.invalid"}), \
                    patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("No network allowed")):
                result = diagnose(path)
            rendered = json.dumps(result)
            self.assertNotIn("fixture-secret", rendered)
            self.assertNotIn("fixture.invalid", rendered)
            self.assertTrue(result["checks"][-1]["credentials_present"])
            self.assertFalse(result["checks"][-1]["endpoint_contacted"])
