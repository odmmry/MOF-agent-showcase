import unittest
from pathlib import Path
import hashlib
import tempfile

from scripts.prepare_pu_provider_holdout import partition_components, checked_parent_cifs


class ProviderHoldoutTests(unittest.TestCase):
    def test_parent_corruption_stops_population_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cifs").mkdir()
            parent = root / "cifs" / "original.cif"
            parent.write_bytes(b"original frozen input")
            rows = {"original": dict(id="original", status="success", cif_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())}
            self.assertEqual(checked_parent_cifs(rows, set(), set(), root, root), [parent])
            parent.write_bytes(b"changed input")
            with self.assertRaisesRegex(ValueError, "Frozen parent CIF changed"):
                checked_parent_cifs(rows, set(), set(), root, root)
            parent.unlink()
            with self.assertRaises(FileNotFoundError):
                checked_parent_cifs(rows, set(), set(), root, root)

    def test_entire_publication_chain_is_removed_without_dropping_holdout(self):
        rows = [
            dict(id="fresh-provider", observed_label=0, partition_role="holdout", chemical_group="C7O2"),
            dict(id="old-paper-a", observed_label=1, partition_role="development", chemical_group="C7O2", doi="10.1234/example"),
            dict(id="old-paper-b", observed_label=1, partition_role="development", chemical_group="C11N2", doi="10.1234/example"),
            dict(id="old-link-c", observed_label=0, partition_role="development", chemical_group="C11N2"),
            dict(id="independent", observed_label=1, partition_role="development", chemical_group="C13O4"),
        ]
        partition_components(rows, "fixed-provider-study")
        self.assertEqual(rows[0]["split"], "test")
        self.assertEqual([row["partition_role"] for row in rows[1:4]], ["excluded-development"] * 3)
        self.assertEqual(rows[4]["partition_role"], "development")
        self.assertNotEqual(rows[4]["group_id"], rows[0]["group_id"])
        self.assertEqual(len(rows), 5)

    def test_failed_holdout_still_blocks_matching_family(self):
        rows = [
            dict(id="unreadable", observed_label=1, partition_role="holdout", status="failed", csd_family="ABCDEF"),
            dict(id="old-variant", observed_label=1, partition_role="development", status="success", csd_family="ABCDEF"),
        ]
        partition_components(rows, "fixed-provider-study")
        self.assertEqual(rows[0]["split"], "test")
        self.assertEqual(rows[0]["status"], "failed")
        self.assertEqual(rows[1]["split"], "excluded")

    def test_duplicate_identity_is_rejected_before_grouping(self):
        rows = [dict(id="same", observed_label=0, partition_role="holdout"),
                dict(id="same", observed_label=1, partition_role="development")]
        with self.assertRaisesRegex(ValueError, "Duplicate candidate identity"):
            partition_components(rows, "fixed-provider-study")


if __name__ == "__main__":
    unittest.main()
