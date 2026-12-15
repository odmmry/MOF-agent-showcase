import importlib.util
from pathlib import Path
import unittest


path = Path(__file__).resolve().parents[1] / "scripts/prepare_pu_raw_multisource.py"
spec = importlib.util.spec_from_file_location("prepare_pu_raw_multisource", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
partition_spec = importlib.util.spec_from_file_location("partition_pu_development", path.with_name("partition_pu_development.py"))
partition = importlib.util.module_from_spec(partition_spec)
partition_spec.loader.exec_module(partition)


class RawMultisourceIdentityTests(unittest.TestCase):
    def test_partition_rejects_leaked_groups_and_retains_failed_identities(self):
        rows = [{"id": "a", "group_id": "g1", "split": "train", "status": "failed"},
                {"id": "b", "group_id": "g2", "split": "validation", "status": "success"},
                {"id": "c", "group_id": "g3", "split": "test", "status": "failed"}]
        partition.validate_partition(rows)
        for broken in [rows + [dict(rows[0], id="d", split="test")], rows + [rows[0]],
                       [dict(rows[0], split="unknown")] + rows[1:], rows[:2]]:
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                partition.validate_partition(broken)

    def test_publication_aliases_normalize_but_unknowns_do_not_form_one_group(self):
        for value in ["https://doi.org/10.1000/ABC", " HTTP://DX.DOI.ORG/10.1000/abc ", "DOI: 10.1000/ABC"]:
            self.assertEqual(module.normalize_doi(value), "10.1000/abc")
        for value in [None, "unknown", "-", "https://example.org/a", "10.1000/a b"]:
            self.assertIsNone(module.normalize_doi(value))

    def test_grouping_is_transitive_across_publication_geometry_and_chemistry(self):
        # Artificial identities, not laboratory labels.
        rows = [
            {"id": "p1", "observed_label": 1, "doi": "10.1000/a", "chemical_group": "C2O"},
            {"id": "p2", "observed_label": 1, "doi": "https://doi.org/10.1000/a", "chemical_group": "C3N"},
            {"id": "u1", "observed_label": 0, "doi": "10.1000/generation", "chemical_group": "C3N", "cif_sha256": "one"},
            {"id": "u2", "observed_label": 0, "doi": "10.1000/generation", "chemical_group": "C4O", "cif_sha256": "one"},
            {"id": "u3", "observed_label": 0, "doi": "10.1000/generation", "chemical_group": "C7O"}]
        module.group_records(rows, "test-only-seed")
        self.assertEqual(len({row["group_id"] for row in rows[:4]}), 1)
        self.assertEqual(len({row["split"] for row in rows[:4]}), 1)
        # U share a generation paper, so DOI independence is explicitly not claimed.
        self.assertNotEqual(rows[3]["group_id"], rows[4]["group_id"])
        original = {row["id"]: (row["group_id"], row["split"]) for row in rows}
        module.group_records(list(reversed(rows)), "test-only-seed")
        self.assertEqual(original, {row["id"]: (row["group_id"], row["split"]) for row in rows})

    def test_known_csd_family_views_stay_together_and_duplicate_ids_fail(self):
        rows = [{"id": "a", "observed_label": 1, "csd_family": "ABCDEF"},
                {"id": "b", "observed_label": 1, "csd_family": "ABCDEF"}]
        self.assertEqual(module.csd_family("csd_ABCDEF02_clean"), "ABCDEF")
        module.group_records(rows, "test-only")
        self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])
        with self.assertRaises(ValueError):
            module.group_records([rows[0], rows[0]], "test-only")


if __name__ == "__main__":
    unittest.main()
