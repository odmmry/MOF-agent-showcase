import json
import tempfile
import unittest
from pathlib import Path

from mof_agent.conditions import compare_conditions, validate_query_conditions
from mof_agent.assessment import load_metadata, retrieve_cases
from mof_agent.knowledge import KnowledgeStore
from scripts.build_synthesis_knowledge import build_records


class ConditionComparisonTests(unittest.TestCase):
    def test_legacy_reported_units_are_converted_without_changing_source(self):
        original = {"reported_temperature_C": 140, "reported_duration_hours": 24, "solvent": "DMF"}
        result = compare_conditions({"temperature_C": 140, "hold_time_min": 1440, "solvent": " dmf "}, original)
        self.assertEqual(result["mean_fixed_scale_l1"], 0)
        self.assertEqual(result["different_fields"], [])
        self.assertEqual(result["unknown_fields"], [])
        self.assertNotIn("hold_time_min", original)

    def test_unknown_and_conflicting_case_fields_are_not_treated_as_equal(self):
        result = compare_conditions({"temperature_C": 100, "hold_time_min": 10},
                                    {"temperature_C": 100, "reported_temperature_C": 110})
        self.assertEqual(set(result["unknown_fields"]), {"temperature_C", "hold_time_min"})
        self.assertIsNone(result["mean_fixed_scale_l1"])

    def test_stock_volume_comparison_requires_explicit_equal_concentrations(self):
        query = {"AlCl3_6H2O_stock_mL": 1}
        case = {"AlCl3_6H2O_stock_mL": 1, "stock_concentration_mg_mL": 100}
        self.assertEqual(compare_conditions(query, case)["unknown_fields"], ["AlCl3_6H2O_stock_mL"])
        query["stock_concentration_mg_mL"] = 50
        result = compare_conditions(query, case)
        self.assertIn("AlCl3_6H2O_stock_mL", result["unknown_fields"])
        self.assertIn("stock_concentration_mg_mL", result["different_fields"])
        query["stock_concentration_mg_mL"] = 100
        self.assertEqual(compare_conditions(query, case)["mean_fixed_scale_l1"], 0)

    def test_nonfinite_and_ambiguous_metadata_are_rejected_by_public_loader(self):
        for bad in [{"temperature": 100}, {"hold_time_min": -1}, {"temperature_C": True},
                    {"added_water_mL": float("nan")}, {"temperature_C": -273.15}, {"solvent": ""}]:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "metadata.json"
                path.write_text(json.dumps({"candidates": [{"path": "candidate.cif", "synthesis_conditions": bad}]}))
                with self.assertRaises(ValueError):
                    load_metadata(path)
        validate_query_conditions({"temperature_C": 100, "hold_time_min": 10, "added_water_mL": 0})

    def test_extreme_finite_input_does_not_emit_infinity(self):
        result = compare_conditions({"added_water_mL": 1e308}, {"added_water_mL": 0})
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["unknown_fields"], ["added_water_mL"])

    def test_explicit_conditions_retrieve_matching_experiment_without_hiding_no_product(self):
        records = build_records(Path(__file__).resolve().parents[1] / "knowledge/sources/actmof/anchors_mof321.csv")
        query = next(r for r in records if r["id"] == "actmof.mof321.073")
        conditions = {k: v for k, v in query["synthesis_conditions"].items() if k != "transfer_to_candidate"}
        with tempfile.TemporaryDirectory() as directory:
            store = KnowledgeStore(Path(directory) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {"material_id": "MOF-321", "synthesis_conditions": conditions},
                             "structure": {"metals": ["Al"]}, "thermal": {}}
                found = retrieve_cases(candidate, store)
                self.assertEqual(found[0]["id"], query["id"])
                self.assertEqual(found[0]["similarity"]["condition_comparison"]["mean_fixed_scale_l1"], 0)
                self.assertIn("no_product_reported", {r["record"]["observation"]["kind"] for r in found})
                self.assertTrue(all(r["record"]["synthesis_outcome"] == "unknown" for r in found))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
