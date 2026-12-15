"""Optional distance-only source diagnostic. Never an input to ranking."""
import gzip
import hashlib
import json
import math
import struct

MODEL_SHA = "d5bd87299cfe8619d675ce42f25dac154987b4161e1e1e5e9a43f22a56330044"


def score(model, values):
    # CatBoost quantizes floating-point inputs to single precision.
    x = struct.unpack("<82f", struct.pack("<82f", *values))
    if not all(math.isfinite(v) for v in x):
        raise ValueError("Nonfinite distance descriptor")
    total = 0.
    for splits, leaves in model["trees"]:
        index = sum((x[j] > border) << i for i, (j, border) in enumerate(splits))
        total += leaves[index]
    scale, (bias,) = model["scale_bias"]
    return 1 / (1 + math.exp(-(scale * total + bias)))


def load_model(root):
    from pathlib import Path
    with gzip.open(Path(root) / "data/models/distance_v1/trees.json.gz", "rb") as f:
        raw = f.read(2_000_000)
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Distance model fingerprint mismatch")
    return json.loads(raw)


def predict(model, directory, reference):
    if reference.get("status") != "success" or reference.get("input_graph_policy") != "stable-v1":
        raise ValueError("Requires successful stable-v1 P/U descriptors")
    data = json.loads((directory / "pu-features.json").read_text())
    digest = hashlib.sha256((directory / "pu-normalized.cif").read_bytes()).hexdigest()
    if data["graph_policy"] != "stable-v1" or data["cif_sha256"] != digest or reference["normalized_cif_sha256"] != digest:
        raise ValueError("Unexpected descriptor graph or CIF fingerprint")
    fields = dict(zip(data["feature_names"], data["features"]))
    if len(fields) != len(data["feature_names"]) or len(fields) != len(data["features"]):
        raise ValueError("Malformed descriptor schema")
    values = [fields[k] for k in model["names"]]
    return dict(status="success", score=score(model, values), model_sha256=MODEL_SHA,
                normalized_cif_sha256=digest, feature_count=len(values), ranking_eligible=False,
                semantics="Reported vs unverified source only. Applicability unknown. No experimental probability.")


def annotate(candidates, root, raw):
    try:
        model = load_model(root)
    except (OSError, EOFError, ValueError) as exc:
        error = str(exc)
        model = None
    for candidate in candidates:
        if candidate["priority"]["grade"] == "D":
            candidate["distance_diagnostic"] = {"status": "not_run", "error": "Invalid input"}
            continue
        try:
            if model is None:
                raise ValueError(error)
            candidate["distance_diagnostic"] = predict(
                model, raw / "synth" / candidate["id"], candidate["synth"].get("mof_pu_reference", {}))
        except (ValueError, KeyError, TypeError, OSError, OverflowError, struct.error) as exc:
            candidate["distance_diagnostic"] = {"status": "failed", "error": str(exc)}
