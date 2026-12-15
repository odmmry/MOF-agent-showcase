"""Fetch the fixed public SI subset; no CSD login or licensed CSD-only structures."""
import argparse
import json
from pathlib import Path

from fetch_pu_sources import download_verified, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = Path(__file__).resolve().parents[1] / "configs/pu_raw_multisource_v4.json"
    definition = json.loads(protocol.read_text())["sources"]["core2024"]
    files = dict(definition["metadata_md5"])
    files[definition["archive"]] = definition["archive_md5"]
    artifacts = []
    for name, md5 in sorted(files.items()):
        source = {"name": "15055758-" + name, "url": "https://zenodo.org/api/records/15055758/files/" + name + "/content",
                  "algorithm": "md5", "checksum": md5}
        target = download_verified(source, args.output)
        artifacts.append(dict(source, sha256=digest(target, "sha256"), bytes=target.stat().st_size))
        print("Verified", name, flush=True)
    provenance = {"source": definition["record"], "license": definition["license"],
                  "attribution": "Chung and coauthors, CoRE MOF 2024 SI public release, Zenodo record 15055758",
                  "scope": "Public supplementary-information release; CR/NCR are structural curation categories, not synthesis success/failure",
                  "protocol_sha256": digest(protocol, "sha256"), "files": artifacts}
    (args.output / "source_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"status": "success", "files": len(artifacts)}))


if __name__ == "__main__":
    main()
