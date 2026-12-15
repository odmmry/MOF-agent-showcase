"""Rebuild the portable 82-feature research scorer and check against archived scores."""
import gzip
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path

from scripts.pu_distance_trial import NAMES, ROOT, features, fit, read


def export():
    x = features("development")
    classifier = fit(x)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        classifier.save_model(str(path), format="json")
        raw = read(path)
    trees = []
    for tree in raw["oblivious_trees"]:
        if any(s["split_type"] != "FloatFeature" for s in tree["splits"]):
            raise ValueError("Only numerical splits are supported")
        trees.append(([(s["float_feature_index"], s["border"]) for s in tree["splits"]], tree["leaf_values"]))
    artifact = dict(names=NAMES, scale_bias=raw["scale_and_bias"], trees=trees)
    from mof_agent.distance import score
    saved = read(ROOT / "scores.json")
    for cohort, vectors in [("development", x), ("historical", features("holdout"))]:
        error = max(abs(score(artifact, vectors[r["id"]])-r["distance"]) for r in saved[cohort])
        print(cohort, len(saved[cohort]), error)
        if error > 1e-12:
            raise ValueError("Frozen scores differ")
    payload = json.dumps(artifact, separators=(",", ":"), allow_nan=False).encode()
    print(hashlib.sha256(payload).hexdigest())
    dest = Path("data/models/distance_v1/trees.json.gz")
    with dest.open("xb") as handle:
        handle.write(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    export()
