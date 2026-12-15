import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("native_demo", ROOT / "scripts/run_native_agent_demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class NativeDispatchTests(unittest.TestCase):
    def setUp(self):
        self.definition = json.loads((ROOT / "tools/mof_assess.json").read_text())
        self.expected = {"inputs": ["input.cif"], "config_path": "config.json", "output": "new-output",
                         "metadata_path": None, "no_llm": False, "target_temperature_C": None}

    def message(self, args):
        return {"tool_calls": [{"id": "call-fixture", "type": "function", "function": {
            "name": "mof_assess", "arguments": json.dumps(args)}}]}

    def test_only_exact_bounded_arguments_are_dispatched(self):
        _, result = demo.validate_native_call(self.message(self.expected), self.definition, self.expected)
        self.assertEqual(result, self.expected)
        changed = dict(self.expected, output="some-other-directory")
        with self.assertRaises(ValueError):
            demo.validate_native_call(self.message(changed), self.definition, self.expected)

    def test_extra_tool_calls_are_not_executed(self):
        message = self.message(self.expected)
        message["tool_calls"] *= 2
        with self.assertRaises(ValueError):
            demo.validate_native_call(message, self.definition, self.expected)
