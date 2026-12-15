"""Download the immutable author-published MOFSimplify dataset (CC BY 4.0)."""
import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

RECORD_URL = "https://zenodo.org/api/records/5737968"
ARCHIVE_SHA256 = "799e7b5076d07f259e579664e81f44e80f6bcecd7a6470e53d82976321d17372"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Use a cached SciData.zip (same checksum required)")
    parser.add_argument("--training-only", action="store_true", help="Extract only the published training CSV and README for frozen model restoration")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.load(urllib.request.urlopen(RECORD_URL, timeout=60))
    item = next(f for f in metadata["files"] if f["key"] == "SciData.zip")
    data = args.archive.read_bytes() if args.archive else urllib.request.urlopen(item["links"]["self"], timeout=180).read()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Dataset archive SHA256 mismatch")
    paths = ["models/thermal/" + name + ".csv" for name in ["train", "val", "test"]]
    paths += ["models/thermal_stability_ANN.h5", "json/thermal/thermal_stability.json", "README.txt"]
    if args.training_only:
        paths = ["models/thermal/train.csv", "README.txt"]
    manifest = {"record": RECORD_URL, "doi": "10.5281/zenodo.5737968",
                "title": metadata["metadata"]["title"], "authors": metadata["metadata"]["creators"],
                "license": metadata["metadata"]["license"],
                "archive_url": item["links"]["self"], "archive_sha256": ARCHIVE_SHA256,
                "training_only_extraction": args.training_only, "files": {}}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for path in paths:
            content = archive.read("SciData/" + path)
            destination = args.output / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            manifest["files"][path] = hashlib.sha256(content).hexdigest()
    (args.output / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
