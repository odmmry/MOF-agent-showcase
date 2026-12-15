"""Validate native ABI semantics, not material property labels or seed selection."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

from scripts.prepare_thermal import darwin_sampling_runtime


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("cc"), "C compiler required for native ABI checks")
class SamplingCompatibilityTests(unittest.TestCase):
    def test_compiled_rand_and_rand_r_match_frozen_native_darwin_sequences(self):
        reference = json.loads((ROOT / "data/reference/darwin_rand_sequence.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            library = Path(folder) / ("sampling.dylib" if platform.system() == "Darwin" else "sampling.so")
            flags = ["-dynamiclib"] if platform.system() == "Darwin" else ["-shared", "-fPIC"]
            subprocess.run([shutil.which("cc"), *flags, "-O2", "-std=c99",
                            str(ROOT / "native/darwin_rand_compat.c"), "-o", str(library)], check=True, capture_output=True)
            native = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
            native.srand.argtypes = [ctypes.c_uint]
            native.srand.restype = None
            native.rand.argtypes, native.rand.restype = [], ctypes.c_int
            native.rand_r.argtypes, native.rand_r.restype = [ctypes.POINTER(ctypes.c_uint)], ctypes.c_int
            for record in reference["records"]:
                with self.subTest(seed=record["seed"]):
                    native.srand(record["seed"])
                    self.assertEqual([native.rand() for _ in record["values"]], record["values"])
                    seed = ctypes.c_uint(record["seed"])
                    self.assertEqual([native.rand_r(ctypes.byref(seed)) for _ in record["values"]], record["values"])

    @unittest.skipUnless((platform.system(), platform.machine()) == ("Linux", "x86_64"), "Linux ELF interposition check")
    def test_launcher_interposes_only_its_native_child_and_records_all_assets(self):
        before = dict(os.environ)
        with tempfile.TemporaryDirectory(prefix="sampling runtime ") as folder:
            root = Path(folder)
            (root / "bin").mkdir()
            source = root / "probe.c"
            source.write_text('#include <stdlib.h>\n#include <stdio.h>\nint main(void) {srand(1); printf("%d\\n", rand()); return 0;}\n')
            subprocess.run([shutil.which("cc"), str(source), "-o", str(root / "bin/network")], check=True)
            resources = {}

            def write(name, data):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                resources[name] = hashlib.sha256(data).hexdigest()

            policy = darwin_sampling_runtime(root, write)
            (root / "bin/network").chmod(0o755)
            self.assertEqual(subprocess.check_output([str(root / "bin/network")], text=True).strip(), "16807")
            self.assertTrue(policy["experimental"])
            self.assertEqual(set(resources), {"bin/network", "bin/network.native", "lib/libdarwin_rand.so", "native-source/darwin_rand_compat.c"})
            for name, expected in resources.items():
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)
        self.assertEqual(dict(os.environ), before)
