import copy
import tempfile
import unittest
import json
from pathlib import Path

from mof_agent.assessment import retrieve_cases, load_metadata
from mof_agent.conditions import validate_query_conditions
from mof_agent.knowledge import KnowledgeStore, validate_record
from scripts.build_fe_bdc_knowledge import SOURCE, build_fe_bdc_records
from scripts.build_mocof1_knowledge import SOURCE as MOCOF_SOURCE, build_mocof1_records
from scripts.build_synthesis_knowledge import build_records, build_campaign_records


class MeasuredSynthesisTests(unittest.TestCase):
    def test_mocof1_fit_zero_and_missing_are_distinct_condition_records(self):
        records = build_mocof1_records(Path(__file__).resolve().parents[1] / MOCOF_SOURCE)
        self.assertEqual(len(records), 183)
        for record in records:
            validate_record(record)
            validate_query_conditions(record["synthesis_conditions"])
            self.assertEqual(record["synthesis_outcome"], "unknown")
        by_id = {r["source"]["record_id"]: r for r in records}
        self.assertEqual(by_id["KE-065"]["observation"]["fitted_target_mole_fraction"], 0)
        missing = by_id["KE-113"]
        self.assertEqual(missing["observation"]["kind"], "pxrd_phase_fit_missing")
        self.assertNotIn("fitted_target_mole_fraction", missing["observation"])
        self.assertNotIn("metal_amount_mmol", missing["synthesis_conditions"])
        self.assertNotIn("water_amount_mmol", missing["synthesis_conditions"])
        self.assertIn("用量未记录", missing["conditions_summary"])
        with tempfile.TemporaryDirectory() as folder:
            store = KnowledgeStore(Path(folder) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {}, "structure": {"metals": ["Co"]}, "thermal": {}}
                self.assertEqual(retrieve_cases(candidate, store), [])
                candidate["metadata"] = {"material_id": "MOCOF-1",
                                         "synthesis_conditions": by_id["KE-065"]["synthesis_conditions"]}
                found = retrieve_cases(candidate, store)
                self.assertEqual(found[0]["record"]["source"]["record_id"], "KE-065")
                self.assertEqual(found[0]["similarity"]["condition_scope"], "match_on_provided_fields")
                self.assertEqual({r["record"]["observation"]["kind"] for r in found},
                                 {"pxrd_target_fraction_zero", "pxrd_target_fraction_positive", "pxrd_phase_fit_missing"})
                self.assertTrue(all(not r["similarity"]["exact_cif_hash"] and
                                    r["similarity"]["cif_identity"] == "not_comparable" for r in found))
            finally:
                store.close()

    def test_iron_campaign_preserves_mixtures_and_precursor_differences(self):
        records = build_fe_bdc_records(Path(__file__).resolve().parents[1] / SOURCE)
        self.assertEqual(len(records), 10)
        self.assertEqual(len({r["source"]["record_id"] for r in records}), 7)
        for record in records:
            validate_record(record)
            validate_query_conditions(record["synthesis_conditions"])
            self.assertEqual(record["synthesis_outcome"], "unknown")
            self.assertEqual(record["expert_review"]["status"], "draft")
        query = next(r for r in records if r["source"]["record_id"] == "S-1")["synthesis_conditions"]
        with tempfile.TemporaryDirectory() as folder:
            store = KnowledgeStore(Path(folder) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {}, "structure": {"metals": ["Fe"]}, "thermal": {}}
                self.assertEqual(retrieve_cases(candidate, store), [])
                candidate["metadata"] = {"material_id": "MIL-88B(Fe)", "synthesis_conditions": query}
                found = retrieve_cases(candidate, store)
                self.assertEqual([r["record"]["source"]["record_id"] for r in found], ["S-1", "S-2", "S-4"])
                mixture = found[1]
                self.assertEqual(mixture["record"]["observation"]["reported_phases"], ["MIL-88B(Fe)", "MIL-101(Fe)"])
                self.assertEqual(mixture["similarity"]["condition_comparison"]["different_fields"], ["metal_precursor"])
                self.assertFalse(mixture["similarity"]["exact_cif_hash"])
            finally:
                store.close()

    def test_validation_campaign_units_and_prediction_separation(self):
        records = build_campaign_records(Path(__file__).resolve().parents[1] / "knowledge/sources/actmof/campaigns")
        self.assertEqual(len(records), 72)
        self.assertEqual(len({r["material_id"] for r in records}), 6)
        first = records[0]
        self.assertAlmostEqual(first["synthesis_conditions"]["AlCl3_6H2O_stock_mL"], .18)
        self.assertEqual(first["synthesis_conditions"]["linker_amount_mmol"], .1)
        self.assertEqual(first["observation"]["crystallinity_index_q"], 1634)
        self.assertNotIn("predicted_q_mean", json.dumps(first))
        for record in records:
            validate_record(record)
            self.assertEqual(record["synthesis_outcome"], "unknown")
        with tempfile.TemporaryDirectory() as folder:
            store = KnowledgeStore(Path(folder) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {"material_id": "MIL-160"}, "structure": {"metals": ["Al"]}, "thermal": {}}
                found = retrieve_cases(candidate, store)
                self.assertTrue(found)
                self.assertTrue(all(r["record"]["material_id"] == "MIL-160" for r in found))
            finally:
                store.close()

    def test_material_identity_survives_public_metadata_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metadata.json"
            path.write_text(json.dumps({"candidates": [{"path": "candidate.cif", "material_id": "MOF-321"}]}))
            self.assertEqual(next(iter(load_metadata(path).values()))["material_id"], "MOF-321")

    def test_measured_only_deduplication_and_condition_scope(self):
        records = build_records(Path(__file__).resolve().parents[1] / "knowledge/sources/actmof/anchors_mof321.csv")
        self.assertEqual(len(records), 95)
        self.assertNotIn("actmof.mof321.031", [r["id"] for r in records])
        for record in records:
            validate_record(record)
            self.assertEqual(record["synthesis_outcome"], "unknown")
            self.assertEqual(record["observation"]["evidence_type"], "measured")
            self.assertEqual(record["expert_review"]["status"], "draft")
        with tempfile.TemporaryDirectory() as folder:
            store = KnowledgeStore(Path(folder) / "cases.sqlite")
            try:
                store.import_records(records, actor="unit-test")
                candidate = {"metadata": {}, "structure": {"metals": ["Al"]}, "thermal": {}}
                self.assertEqual(retrieve_cases(candidate, store), [])
                candidate["metadata"]["material_id"] = "mof-321"
                retrieved = retrieve_cases(candidate, store)
                self.assertEqual(len(retrieved), 4)
                self.assertEqual({r["record"]["observation"]["kind"] for r in retrieved},
                                 {"no_product_reported", "positive_crystallinity_index"})
                self.assertTrue(all(not r["similarity"]["exact_cif_hash"] for r in retrieved))
            finally:
                store.close()

    def test_scope_without_identity_is_rejected(self):
        record = build_records(Path(__file__).resolve().parents[1] / "knowledge/sources/actmof/anchors_mof321.csv")[0]
        record = copy.deepcopy(record)
        del record["material_id"]
        with self.assertRaises(ValueError):
            validate_record(record)


if __name__ == "__main__":
    unittest.main()
