from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_cod_candidate_source import check_originals


class CodReviewSampleTests(unittest.TestCase):
    def test_malformed_metadata_retains_sha_and_subsequent_accessions(self):
        raw = b"data_7000001\nloop_\n_a\n_b\n1 2 3 4 5\n"
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "7000001.cif").write_bytes(raw)
            rows = check_originals([{"cod_id": "7000001"}, {"cod_id": "7000002"}], path)
        self.assertEqual(rows[0]["status"], "cif_metadata_parse_failed")
        self.assertEqual(rows[0]["sha256"], sha256(raw).hexdigest())
        self.assertEqual(rows[1]["status"], "missing")
