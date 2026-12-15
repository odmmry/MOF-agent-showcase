"""Prepare pinned model assets and a host-compatible Zeo++ runtime."""
import argparse
import ast
import hashlib
import io
import json
import platform
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

REV = "242a68b1137e1026da0f28843df5c8c25bf59ada"
ZEO_URL = "https://conda.anaconda.org/conda-forge/osx-arm64/zeopp-lsmo-0.4.7-hb7217d7_0.conda"
ZEO_SHA256 = "aba76a392b055ae3b268a177840c7a442350a85e73a94eeb434cf09da404a8f8"
ZEO_ARTIFACTS = {
    ("Darwin", "arm64"): {"url": ZEO_URL, "sha256": ZEO_SHA256, "version": "zeopp-lsmo 0.4.7 hb7217d7_0"},
    ("Linux", "x86_64"): {
        "url": "https://conda.anaconda.org/conda-forge/linux-64/zeopp-lsmo-0.4.7-h27087fc_0.conda",
        "sha256": "0386ebfea644cc8ab2663652ed95b14c5f38f293bf1e0cc01fd148ffbf97d131",
        "version": "zeopp-lsmo 0.4.7 h27087fc_0"},
}


def darwin_sampling_runtime(root, write):
    """Opt-in, child-local libc sampling intervention, not a model change."""
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise ValueError("darwin-rand-v1 is an experimental Linux x86-64 profile only")
    compiler = shutil.which("cc")
    if not compiler:
        raise RuntimeError("darwin-rand-v1 requires a C compiler (cc)")
    write("bin/network.native", (root / "bin/network").read_bytes())
    (root / "bin/network.native").chmod(0o755)
    source = Path(__file__).resolve().parents[1] / "native/darwin_rand_compat.c"
    write("native-source/darwin_rand_compat.c", source.read_bytes())
    library = root / "lib/libdarwin_rand.so"
    library.parent.mkdir()
    command = [compiler, "-shared", "-fPIC", "-O2", "-std=c99",
               str(root / "native-source/darwin_rand_compat.c"), "-o", str(library)]
    subprocess.run(command, check=True, capture_output=True, timeout=60)
    write("lib/libdarwin_rand.so", library.read_bytes())
    # LD_PRELOAD affects only this execve child, never the calling Python worker.
    write("bin/network", b'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
root = Path(__file__).resolve().parent.parent
native = str(root / "bin/network.native")
environment = dict(os.environ)
# The loader splits LD_PRELOAD before expanding ORIGIN; keep paths containing
# spaces out of its list syntax. ORIGIN is the native executable's directory.
environment["LD_PRELOAD"] = "$ORIGIN/../lib/libdarwin_rand.so"
os.execve(native, [native, *sys.argv[1:]], environment)
''')
    return {"name": "darwin-rand-v1", "experimental": True,
            "compiler": subprocess.check_output([compiler, "--version"], text=True, timeout=10).splitlines()[0],
            "compile_argv": command,
            "scope": "Darwin BSD rand/srand/rand_r compatibility in Zeo++ child only; unchanged seeds, sample counts and radii"}


def platform_zeopp(artifact):
    import zstandard
    with urllib.request.urlopen(artifact["url"], timeout=120) as response:
        data = response.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError("Zeo++ package checksum/size mismatch")
    selected = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for section in archive.namelist():
            if not section.endswith(".tar.zst"):
                continue
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(archive.read(section))) as stream:
                unpacked = stream.read()
            with tarfile.open(fileobj=io.BytesIO(unpacked)) as payload:
                for member in ["bin/network", "info/licenses/LICENSE"]:
                    try:
                        content = payload.extractfile(member)
                    except KeyError:
                        continue
                    if content:
                        selected[member] = content.read()
    if set(selected) != {"bin/network", "info/licenses/LICENSE"}:
        raise ValueError("Pinned native package is missing its executable or license")
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    native = p.add_mutually_exclusive_group()
    native.add_argument("--zeopp", type=Path, help="Explicit executable for other platforms")
    native.add_argument("--legacy-linux-zeopp", action="store_true", help="Reproduce the old upstream Linux binary for diagnostics")
    p.add_argument("--random-policy", choices=["platform-native", "darwin-rand-v1"], default="platform-native",
                   help="Explicit experimental Linux-only sampling compatibility; default retains native libc")
    args = p.parse_args()
    if args.random_policy != "platform-native" and (args.zeopp or args.legacy_linux_zeopp):
        p.error("Experimental sampling requires the pinned Linux 0.4.7 binary")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifest = {"upstream": "https://github.com/ahian-lee/MOF_synth_prediction",
                "revision": REV, "resources": {}}

    def write(relative, data):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest["resources"][relative] = hashlib.sha256(data).hexdigest()

    def source(path):
        return subprocess.check_output(["git", "show", f"{REV}:{path}"], cwd=args.upstream)

    prefix = "mofsimplify_extensions/runtime/"
    for name in ["final_model_T_few_epochs.h5", "train.csv"]:
        relative = "model/thermal/ANN/" + name
        write(relative, source(prefix + relative))
    code = source("mofsimplify_extensions/batch_thermal_prediction.py")
    manifest["descriptor_catalog_source_sha256"] = hashlib.sha256(code).hexdigest()
    constants = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("RACS", "GEO"):
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    import pandas as pd
    train = pd.read_csv(root / "model/thermal/ANN/train.csv")
    nonconstant = train.loc[:, (train != train.iloc[0]).any()]
    features = [c for c in nonconstant.columns if c in constants["RACS"] + constants["GEO"]]
    write("feature_names.json", (json.dumps(features, indent=2) + "\n").encode())
    if args.zeopp:
        write("bin/network", args.zeopp.read_bytes())
        manifest["zeopp_source"] = "explicit executable supplied by operator"
    elif args.legacy_linux_zeopp:
        if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
            raise ValueError("Legacy upstream binary is Linux x86-64 only")
        write("bin/network", source(prefix + "zeo++-0.3/network"))
        manifest["zeopp_source"] = "upstream Linux x86-64 Zeo++ binary"
    elif (platform.system(), platform.machine()) in ZEO_ARTIFACTS:
        artifact = ZEO_ARTIFACTS[(platform.system(), platform.machine())]
        for name, content in platform_zeopp(artifact).items():
            write(name, content)
        manifest["zeopp_source"] = artifact
    else:
        raise RuntimeError("Provide a Zeo++ executable built for this platform using --zeopp")
    if args.random_policy == "darwin-rand-v1":
        manifest["random_policy"] = darwin_sampling_runtime(root, write)
    else:
        manifest["random_policy"] = {"name": "platform-native", "experimental": False}
    (root / "bin/network").chmod(0o755)
    (root / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(root)


if __name__ == "__main__":
    main()
