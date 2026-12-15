"""Fetch attributed P/U source archives, with resumable verified downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import zipfile


SOURCES = {
    "qmof": {
        "record": "https://doi.org/10.6084/m9.figshare.13147324.v18", "license": "CC-BY-4.0",
        "name": "qmof_database.zip", "size": 392088304,
        "url": "https://ndownloader.figshare.com/files/59573735",
        "algorithm": "sha256", "checksum": "97d23c0b4f9e5a30888e53dc16222b90443ad7167c3284d2258615d9f44eceef",
        "label": "Reported/hypothetical source metadata; not experimental success/failure",
        "attribution": "Andrew Rosen and coauthors; QMOF v18, Matter 2021 and npj Computational Materials 2022"},
    "core2019": {
        "record": "https://zenodo.org/records/3528250", "license": "CC-BY-4.0",
        "name": "2019-11-01-ASR-public_12020.tar.gz",
        "url": "https://zenodo.org/api/records/3528250/files/2019-11-01-ASR-public_12020.tar.gz/content",
        "algorithm": "sha256", "checksum": "9a15ac96a3c13deba532b0be2d1b9d528580578b6e33f516a8b824e1bf5e2340",
        "label": "P: reported experimental structure, not a candidate recipe guarantee",
        "attribution": "Chung, Haldoupis, Bucior and coauthors; CoRE MOF 2019"},
    "hmof": {
        "record": "https://doi.org/10.6084/m9.figshare.15127758", "license": "CC-BY-4.0",
        "name": "hmof_db_9_18_2021.json.zip", "size": 387532201,
        "url": "https://ndownloader.figshare.com/files/30972655",
        "algorithm": "md5", "checksum": "420f3554b20dee8200b328ed750e631a",
        "label": "U: hypothetical structure; experimental failure is unknown",
        "attribution": "JARVIS hMOF conversion; underlying hypothetical MOFs by Wilmer and coauthors"}}


def digest(path, algorithm):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download_verified(source, directory, attempts=5):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source["name"]
    if target.exists():
        if digest(target, source["algorithm"]) != source["checksum"]:
            raise ValueError("Existing final archive has wrong checksum: " + str(target))
        return target
    partial = target.with_name(target.name + ".part")
    for attempt in range(attempts):
        start = partial.stat().st_size if partial.exists() else 0
        if source.get("size") is not None and start > source["size"]:
            raise ValueError("Partial archive exceeds expected size")
        if source.get("size") != start:
            request = urllib.request.Request(source["url"], headers={"Range": f"bytes={start}-"} if start else {})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != start:
                            raise ValueError("Server returned an inconsistent resume range")
                        if source.get("size") is not None and int(match[3]) != source["size"]:
                            raise ValueError("Remote archive size changed")
                        mode = "ab"
                    elif response.status == 200:
                        mode = "wb"  # Range ignored: replace partial, never append a full response.
                    else:
                        raise ValueError("Unexpected download HTTP status")
                    with partial.open(mode) as stream:
                        for block in iter(lambda: response.read(1024 * 1024), b""):
                            stream.write(block)
            except (OSError, EOFError) as exc:
                print(f"Download interrupted ({type(exc).__name__}); preserving partial archive", flush=True)
        if partial.exists() and digest(partial, source["algorithm"]) == source["checksum"]:
            if source.get("size") is not None and partial.stat().st_size != source["size"]:
                raise ValueError("Checksum matched but archive size did not")
            partial.replace(target)
            return target
        print(f"Archive incomplete after attempt {attempt + 1}: {partial.stat().st_size if partial.exists() else 0} bytes", flush=True)
        if source.get("size") is not None and partial.exists() and partial.stat().st_size >= source["size"]:
            raise ValueError("Complete-sized archive has wrong checksum; inspect source before retrying")
    raise RuntimeError("Download attempts exhausted; partial file retained for a later resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=list(SOURCES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = SOURCES[args.source]
    path = download_verified(source, args.output)
    provenance = dict(source, bytes=path.stat().st_size, sha256=digest(path, "sha256"))
    if args.source == "qmof":
        with zipfile.ZipFile(path) as archive:
            records = json.loads(archive.read("qmof_database/qmof.json"))
        # Reconstruct the exact source-metadata-only view used by the frozen
        # exclusion protocol. No outputs (energies/properties) are retained.
        payload = json.dumps([{key: row[key] for key in ["qmof_id", "name", "info"]} for row in records]).encode()
        expected = "fc9facd7d0f5790d9df6418d283df8c07d2a5a0525b712426b644c6fb548b56b"
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("QMOF source metadata reconstruction differs from frozen exclusion view")
        metadata = args.output / "metadata.json"
        if metadata.exists() and metadata.read_bytes() != payload:
            raise ValueError("Existing QMOF metadata differs; refusing overwrite")
        if not metadata.exists():
            metadata.write_bytes(payload)
        provenance.update(metadata_json_sha256=expected, metadata_records=len(records))
    (args.output / (args.source + "_provenance.json")).write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
