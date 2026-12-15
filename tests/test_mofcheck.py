import unittest

from mof_agent.mofcheck import CHECKS, REVISION, validate_result


class MofCheckerContracts(unittest.TestCase):
    def result(self):
        return {"status": "success", "cif_sha256": "same", "source_revision": REVISION, "version": "pinned",
                "checks": {name: {"status": "success", "value": False} for name in CHECKS}}

    def test_wrong_structure_hash_and_missing_flags_are_rejected(self):
        record = self.result()
        self.assertEqual(validate_result(record, "wrong")["status"], "failed")
        del record["checks"]["has_undercoordinated_c"]
        self.assertEqual(validate_result(record, "same")["status"], "failed")

    def test_risk_is_derived_from_flags_not_worker_summary(self):
        record = self.result(); record["checks"]["has_overcoordinated_c"]["value"] = True
        record["findings"] = []
        self.assertTrue(validate_result(record, "same")["findings"])

    def test_missing_or_nonboolean_checks_do_not_become_negative_flags(self):
        record = self.result(); record["checks"]["has_lone_molecule"]["value"] = None
        self.assertEqual(validate_result(record, "same")["status"], "failed")
        record.update(status="partial", checks=None)
        self.assertEqual(validate_result(record, "same")["status"], "failed")

    def test_low_dimensional_graph_is_not_automatically_a_synthesis_failure(self):
        record = self.result(); record["checks"]["has_3d_connected_graph"]["value"] = False
        self.assertEqual(validate_result(record, "same")["findings"], [])
