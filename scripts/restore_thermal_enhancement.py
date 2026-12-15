"""Reconstruct the frozen selected thermal model from training data only.

This is deployment restoration, not model selection, calibration or a new test.
Partial outputs are retained if fixed numerical reconstruction gates fail.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_inputs(train_csv, runtime):
    protocol_path = ROOT / "data/reference/thermal_rebuild_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    source_path = ROOT / protocol["source_metadata"]
    if sha(source_path) != protocol["source_metadata_sha256"]:
        raise ValueError("Frozen source metadata changed")
    metadata = json.loads(source_path.read_text())
    if sha(train_csv) != protocol["source_training_csv_sha256"]:
        raise ValueError("Published training CSV hash mismatch")
    if sha(runtime / "model/thermal/ANN/final_model_T_few_epochs.h5") != metadata["legacy_ann_sha256"]:
        raise ValueError("Frozen ANN hash mismatch")
    if json.loads((runtime / "feature_names.json").read_text()) != metadata["feature_names"]:
        raise ValueError("Frozen feature order mismatch")
    reference_path = ROOT / "data/reference/thermal_rebuild_training_reference.json"
    if sha(reference_path) != protocol["reference_sha256"]:
        raise ValueError("Frozen numerical reconstruction reference changed")
    if protocol["training_parameters"] != dict(metadata["training_parameters"], iterations=metadata["tree_count"]):
        raise ValueError("Reconstruction parameters differ from the frozen selected model")
    return protocol, metadata, json.loads(reference_path.read_text())


def restore(train_csv, runtime, output):
    protocol, original, reference = frozen_inputs(train_csv, runtime)
    if importlib.metadata.version("catboost") != "1.2.8":
        raise ValueError("Frozen reconstruction requires catboost 1.2.8")
    import numpy as np
    import pandas as pd
    from catboost import CatBoostRegressor
    frame = pd.read_csv(train_csv).rename(columns={"rho": "cell_v"})
    if frame.CoRE_name.tolist() != [r["id"] for r in reference["records"]] or len(frame) != protocol["training_rows"]:
        raise ValueError("Frozen training identities/order mismatch")
    values, target = frame[original["feature_names"]].values, frame["T"].values
    if not np.isfinite(values).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite training values")
    output.mkdir(parents=True, exist_ok=False)
    request = {"protocol_sha256": sha(ROOT / "data/reference/thermal_rebuild_protocol.json"),
               "script_sha256": sha(__file__), "source_metadata_sha256": protocol["source_metadata_sha256"],
               "training_csv_sha256": sha(train_csv), "parameters": protocol["training_parameters"],
               "training_rows": len(frame), "platform": platform.platform(),
               "versions": {p: importlib.metadata.version(p) for p in ["catboost", "numpy", "pandas"]},
               "scope": protocol["scope"], "validation_or_test_csv_read": False}
    (output / "rebuild_request.json").write_text(json.dumps(request, indent=2) + "\n")
    model = CatBoostRegressor(**protocol["training_parameters"])
    model.fit(values, target)
    artifact = output / "catboost.cbm"
    model.save_model(str(artifact))
    # Reload the exported format: checking an in-memory estimator alone does
    # not prove the file that the production adapter will actually consume.
    exported = CatBoostRegressor()
    exported.load_model(str(artifact))
    differences = np.abs(exported.predict(values) - np.asarray([r["catboost_C"] for r in reference["records"]]))
    finite = bool(np.isfinite(differences).all())
    maximum = float(differences.max()) if finite else None
    passed = (finite and exported.tree_count_ == protocol["tree_count"] and
              maximum <= protocol["gates"]["training_vector_catboost_max_abs_difference_C"])
    summary = {"status": "success" if passed else "failed", "training_vectors_checked": len(values),
               "max_abs_catboost_difference_C": maximum, "tree_count": exported.tree_count_,
               "gate_C": protocol["gates"]["training_vector_catboost_max_abs_difference_C"],
               "artifact_sha256": sha(artifact), "request_sha256": sha(output / "rebuild_request.json"),
               "scope": "Numerical reconstruction of a previously selected model; no new accuracy claim"}
    (output / "rebuild_check.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("MOF_THERMAL_REBUILD:" + json.dumps(summary, allow_nan=False), flush=True)
    if not passed:
        raise ValueError("Frozen reconstruction gate failed; artifact retained but no deployable metadata written")
    metadata = dict(original, artifact_sha256=sha(artifact), training_parameters=protocol["training_parameters"],
                    original_training_parameters=original["training_parameters"],
                    reconstruction_provenance=dict(request, request_sha256=summary["request_sha256"],
                                                   original_artifact_sha256=protocol["original_artifact_sha256"]))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    restore(args.train_csv, args.runtime, args.output)


if __name__ == "__main__":
    main()
