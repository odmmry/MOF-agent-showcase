import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mof_agent.assessment import assess_candidates, load_metadata, write_json
from mof_agent.bundle import create_bundle_manifest, pack_bundle, verify_archive, verify_bundle


DATA = Path(__file__).resolve().parents[1] / "data"


def fake_worker(kind, config, inputs, output, variant_inputs=None):
    paths = sorted(inputs.glob("*.cif"))
    if variant_inputs is not None:
        if kind != "thermal":
            raise AssertionError("Only the thermal worker should receive variants")
        paths += sorted(variant_inputs.glob("*.cif"))
    results = {}
    for path in paths:
        result = {"name": path.stem, "status": "success", "model_revision": "test",
                  "cif_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if kind == "synth":
            result.update(CLscore=0.4, model_scores=[0.4], bag=1)
        elif path.stem == "c0001":
            result.update(status="failed", error="Original contains solvent")
        else:
            result.update(thermal_stability_C=381.0, feature_count=1, matched_features=1, imputed_features=[],
                          features={"descriptor": 1.0}, uncertainty={"empirical_interval_C": [280.0, 482.0]})
        results[path.stem] = result
    (output / kind).mkdir()
    write_json(output / kind / "predictions.json", list(results.values()))
    return results, {"tool": kind, "status": "partial" if any(r["status"] == "failed" for r in results.values())
                     else "success"}


class ThermalVariantTests(unittest.TestCase):
    def test_distinct_prediction_and_snapshot_survive_assessment_and_zip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            worker = {"python": "python", "runtime": "runtime"}
            write_json(config, {"project_root": ".", "knowledge_database": "test.sqlite", "synth": worker, "thermal": worker})
            metadata = root / "metadata.json"
            output = root / "assessment"
            entries = []
            variant_path = root / "processed" / "zif8.cif"
            variant_path.parent.mkdir()
            original_path = DATA / "smoke/zif8.cif"
            variant_path.write_bytes(b"# Variant test snapshot\n" + original_path.read_bytes())
            variants = [variant_path, DATA / "thermal_symmetry/mil53fe_asymmetric.cif",
                        root / "missing-variant.cif", variant_path]
            for i, variant in enumerate(variants, 1):
                original = root / f"input-{i}.cif"
                if i != 4:
                    shutil.copyfile(original_path, original)
                entries.append({"path": original.name, "thermal_variant": {
                    "path": str(variant.relative_to(root) if variant.is_relative_to(root) else variant),
                    "source": "Test fixture provenance", "description": "Test pairing only"}})
            write_json(metadata, {"candidates": entries})
            with patch("mof_agent.assessment.run_worker", side_effect=fake_worker):
                result = assess_candidates([root / entry["path"] for entry in entries], config, output, metadata,
                                           no_llm=True, target_temperature_C=250)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(set(result["failed_candidates"]), {"c0001", "c0002", "c0003", "c0004"})
            candidates = {candidate["id"]: candidate for candidate in result["candidates"]}
            first = candidates["c0001"]
            paired = first["thermal_variant"]
            self.assertEqual(first["thermal"]["status"], "failed")
            self.assertNotIn("thermal_variant", first["metadata"])
            self.assertEqual(first["priority"]["temperature_target"]["relation"], "unavailable")
            self.assertEqual(paired["prediction"]["thermal_stability_C"], 381.0)
            self.assertEqual(paired["temperature_target"]["relation"], "interval_at_or_above")
            self.assertEqual(paired["original_cif_sha256"], first["structure"]["cif_sha256"])
            self.assertNotEqual(paired["prediction"]["cif_sha256"], paired["original_cif_sha256"])
            self.assertEqual((output / paired["input_snapshot"]["file"]).read_bytes(), variants[0].read_bytes())
            conflict = candidates["c0002"]["thermal_variant"]
            self.assertIn("metal elements differ", conflict["prediction"]["reason"])
            self.assertEqual(conflict["input_snapshot"]["status"], "rejected")
            self.assertEqual(candidates["c0002"]["thermal"]["status"], "success")
            missing = candidates["c0003"]["thermal_variant"]
            self.assertEqual(missing["input_snapshot"]["status"], "unavailable")
            self.assertIn("existing CIF", missing["prediction"]["reason"])
            self.assertIn("Original CIF", candidates["c0004"]["thermal_variant"]["prediction"]["reason"])
            report = (output / "report.md").read_text()
            self.assertIn("分解温度估计 381.00 °C", report)
            self.assertIn("Test fixture provenance", report)
            archive = root / "assessment.zip"
            receipt = pack_bundle(output, archive)
            self.assertEqual(verify_archive(archive, receipt["manifest_sha256"])["manifest_schema_version"], 3)
            paired["prediction"]["cif_sha256"] = paired["original_cif_sha256"]
            write_json(output / "assessment.json", result)
            create_bundle_manifest(output, result)
            with self.assertRaisesRegex(ValueError, "variant output refers to a different CIF"):
                verify_bundle(output)

    def test_metadata_requires_variant_provenance(self):
        with TemporaryDirectory() as directory:
            metadata = Path(directory) / "metadata.json"
            write_json(metadata, {"candidates": [{"path": "a.cif", "thermal_variant": {"path": "b.cif", "source": " "}}]})
            with self.assertRaisesRegex(ValueError, "requires nonempty path, source and description"):
                load_metadata(metadata)


if __name__ == "__main__":
    unittest.main()
