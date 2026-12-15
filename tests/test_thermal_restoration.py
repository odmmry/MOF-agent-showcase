import tempfile
import unittest
from pathlib import Path

from scripts.restore_thermal_enhancement import restore


class ThermalRestorationBoundaryTests(unittest.TestCase):
    def test_wrong_training_bytes_cannot_create_a_model_or_output_directory(self):
        # Validate before any scientific import, fitting or output creation.
        # A validation/test CSV substituted for training must fail the same way.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = root / "train.csv"
            train.write_text("CoRE_name,T\nNOT-THE-FROZEN-TRAINING-DATA,999\n")
            with self.assertRaisesRegex(ValueError, "training CSV hash mismatch"):
                restore(train, root / "nonexistent-runtime", root / "model")
            self.assertFalse((root / "model").exists())
