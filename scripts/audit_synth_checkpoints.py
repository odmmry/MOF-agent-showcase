"""Compare packaged baseline weights with the pinned original author Git tree."""
import argparse
import hashlib
import json
from pathlib import Path


def git_blob_sha1(content):
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/pu_cgcnn_original_manifest.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    original = json.loads(args.manifest.read_text())
    results = []
    for item in original["resources"]:
        path = args.runtime / "mofsynth" / item["path"]
        content = path.read_bytes()
        actual = git_blob_sha1(content)
        results.append(dict(path=item["path"], expected_git_blob_sha1=item["git_blob_sha1"],
                            actual_git_blob_sha1=actual, sha256=hashlib.sha256(content).hexdigest(),
                            byte_identical=actual == item["git_blob_sha1"] and len(content) == item["size"]))
    if not results:
        raise ValueError("No checkpoints in source manifest")
    result = {"source": {k: v for k, v in original.items() if k != "resources"},
              "source_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "checkpoints_checked": len(results), "identical": sum(r["byte_identical"] for r in results),
              "checkpoints": results,
              "interpretation": "These weights match the original inorganic-crystal model; this is not MOF-domain predictive validation."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k: result[k] for k in ["checkpoints_checked", "identical"]}))
    if result["identical"] != len(results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
