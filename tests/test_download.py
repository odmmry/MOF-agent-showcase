import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("fetch_pu", Path(__file__).parents[1] / "scripts/fetch_pu_sources.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class Response(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status, self.headers = status, headers or {}


class DownloadTests(unittest.TestCase):
    def source(self, content):
        return {"url": "https://example.org/archive", "name": "archive.zip", "size": len(content),
                "algorithm": "sha256", "checksum": hashlib.sha256(content).hexdigest()}

    def test_ignored_range_replaces_partial_instead_of_appending(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "archive.zip.part").write_bytes(b"prefix")
            with patch.object(fetch.urllib.request, "urlopen", return_value=Response(b"full-content")):
                path = fetch.download_verified(self.source(b"full-content"), folder)
            self.assertEqual(path.read_bytes(), b"full-content")

    def test_range_resume_checks_offset_and_final_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "archive.zip.part").write_bytes(b"abc")
            response = Response(b"def", 206, {"Content-Range": "bytes 3-5/6"})
            with patch.object(fetch.urllib.request, "urlopen", return_value=response):
                self.assertEqual(fetch.download_verified(self.source(b"abcdef"), folder).read_bytes(), b"abcdef")

    def test_wrong_complete_bytes_never_become_final_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(fetch.urllib.request, "urlopen", return_value=Response(b"wrong")):
                with self.assertRaises(ValueError):
                    fetch.download_verified(self.source(b"right"), folder)
            self.assertFalse((Path(folder) / "archive.zip").exists())
