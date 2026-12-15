"""Fetch fixed ARC-MOF metadata/small CIF archive; inventory only, no labels or scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

from fetch_pu_sources import download_verified, digest

RECORD = "https://zenodo.org/api/records/16802743"
FILES = {
    "ML_test_set.tar.gz": (22293100, "fa045f108983d0a82309f400a5f39573"),
    "mc-diverse-set.csv": (733580, "d8791f9ee5ee6dba6feaa625f094bc4e"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "request_before_download.json"
    result_path = args.output / "inventory.json"
    if result_path.exists() or protocol_path.exists():
        raise FileExistsError("Use a fresh audit directory; download partials remain recoverable separately")
    payload = urllib.request.urlopen(RECORD, timeout=30).read()
    record = json.loads(payload)
    if record["metadata"].get("license", {}).get("id") != "cc-by-4.0":
        raise ValueError("Unexpected source license")
    remote = {row["key"]: row for row in record["files"]}
    selected = []
    for name, (size, md5) in FILES.items():
        row = remote[name]
        if row["size"] != size or row["checksum"] != "md5:" + md5:
            raise ValueError("Pinned source metadata changed")
        selected.append({"name": name, "size": size, "algorithm": "md5", "checksum": md5,
                         "url": RECORD + "/files/" + name + "/content"})
    (args.output / "record.json").write_bytes(payload)
    protocol_path.write_text(json.dumps({"scope": __doc__, "record": RECORD,
        "license": "CC-BY-4.0", "attribution": "Burner, Luo, White, Mirmiran, Kwon, Boyd, Maley, Gibaldi, Simrod and Woo; ARC-MOF v7, Zenodo 16802743",
        "metadata_sha256": hashlib.sha256(payload).hexdigest(), "files": selected,
        "source_selection": "Small diverse-mc metal-charge ML archive, not a random MOF population",
        "no_predictions": True, "no_preparation_or_train_test_split": True,
        "program_sha256": digest(Path(__file__), "sha256")}, indent=2) + "\n")
    artifacts = []
    for source in selected:
        path = download_verified(source, args.output)
        artifacts.append(dict(source, sha256=digest(path, "sha256"), bytes=path.stat().st_size))
        print("Verified", source["name"], flush=True)
    archive = args.output / "ML_test_set.tar.gz"
    with tarfile.open(archive, "r:gz") as stream:
        members = [m for m in stream.getmembers() if m.isfile() and m.name.lower().endswith(".cif")]
    names = [m.name for m in members]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate archive names")
    # Names are opaque inventory strings. No source class, laboratory outcome,
    # independence or usability is inferred from a directory or prefix.
    inventory = {"scope": __doc__, "artifacts": artifacts,
        "cif_members": len(names), "member_paths": names,
        "directory_counts": dict(Counter(str(Path(name).parent) for name in names)),
        "total_uncompressed_cif_bytes": sum(m.size for m in members),
        "labels_verified": False, "independence_verified": False, "scores_computed": False,
        "caveats": ["Charge-prediction subset, not synthesis ground truth", "May overlap QMOF/CoRE/hypothetical sources already exposed",
                    "Need author metadata and identity/DOI/linker/geometry exclusions before a new reserved protocol",
                    "REPEAT charges or experimental/computational provenance do not determine synthesis success"]}
    result_path.write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({key: inventory[key] for key in ["cif_members", "directory_counts", "scores_computed", "labels_verified"]}), flush=True)


if __name__ == "__main__":
    main()
