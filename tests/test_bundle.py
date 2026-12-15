import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from mof_agent.bundle import MANIFEST, create_bundle_manifest, pack_bundle, verify_archive, verify_bundle


class ArchiveTests(unittest.TestCase):
    def test_partial_archive_preserves_snapshots_and_rejects_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "assessment"
            source = root / "program_source/mof_agent"
            source.mkdir(parents=True)
            script = b"# frozen source\n"
            (source / "sample.py").write_bytes(script)
            rejected = root / "rejected_inputs"
            rejected.mkdir()
            invalid = b"not a CIF\n"
            (rejected / "c0001.cif").write_bytes(invalid)
            snapshot = b"[]"
            (root / "knowledge_index.json").write_bytes(snapshot)
            (root / "report.md").write_text("# Partial\n", encoding="utf-8")
            candidate = {"id": "c0001", "structure": {"status": "failed", "cif_sha256": hashlib.sha256(invalid).hexdigest()},
                         "input_snapshot": {"status": "rejected", "file": "rejected_inputs/c0001.cif"},
                         "retrieved_cases": [], "rules": []}
            candidate.update({tool: {"status": "not_run"} for tool in ("synth", "thermal", "structure_checks")})
            response = {"status": "failed", "candidates": [candidate], "staged_candidate_ids": [], "tool_trace": [],
                        "program_sha256": {"sample.py": hashlib.sha256(script).hexdigest()},
                        "program_source_directory": "program_source/mof_agent",
                        "knowledge_snapshot": {"sha256": hashlib.sha256(snapshot).hexdigest(), "active_records": 0}}
            (root / "assessment.json").write_text(json.dumps(response), encoding="utf-8")
            digest = create_bundle_manifest(root, response)
            target = root.parent / "handoff.zip"
            first = pack_bundle(root, target)
            self.assertEqual(first["manifest_sha256"], digest)
            self.assertEqual(verify_archive(target, digest), verify_bundle(root, digest))
            with self.assertRaises(FileExistsError):
                pack_bundle(root, target)
            self.assertEqual(first["archive_sha256"], pack_bundle(root, root.parent / "duplicate.zip")["archive_sha256"])
            clean = target.read_bytes()
            with zipfile.ZipFile(target, "a") as archive:
                archive.writestr("unlisted.txt", "not in manifest")
            with self.assertRaisesRegex(ValueError, "unlisted"):
                verify_archive(target, digest)
            target.write_bytes(clean)
            with zipfile.ZipFile(target) as archive:
                files = {name: archive.read(name) for name in archive.namelist()}
            files["rejected_inputs/c0001.cif"] = b"changed input"
            with zipfile.ZipFile(target, "w") as archive:
                for name, contents in files.items():
                    archive.writestr(name, contents)
            with self.assertRaisesRegex(ValueError, "hash mismatch: rejected_inputs"):
                verify_archive(target, digest)
            manifest = json.loads(files[MANIFEST])
            manifest["files"]["rejected_inputs/c0001.cif"] = hashlib.sha256(files["rejected_inputs/c0001.cif"]).hexdigest()
            files[MANIFEST] = json.dumps(manifest).encode()
            with zipfile.ZipFile(target, "w") as archive:
                for name, contents in files.items():
                    archive.writestr(name, contents)
            with self.assertRaisesRegex(ValueError, "Rejected input differs from recorded CIF provenance"):
                verify_archive(target)


if __name__ == "__main__":
    unittest.main()
