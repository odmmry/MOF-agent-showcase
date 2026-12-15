"""Export the frozen selected CatBoost+ANN model for the CIF adapter."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    selection_file = args.benchmark / "selection.json"
    selection = json.loads(selection_file.read_text())
    protocol = json.loads((args.benchmark / "protocol.json").read_text())
    if sha(args.benchmark / "protocol.json") != selection["protocol_sha256"]:
        raise ValueError("Protocol changed after selection")
    if selection.get("kind") != "catboost":
        raise ValueError("This exporter supports the frozen CatBoost blend only")
    train_file = args.data / "models/thermal/train.csv"
    if sha(train_file) != protocol["data_sha256"]["train"]:
        raise ValueError("Training data mismatch")
    model_file = args.benchmark / "models" / (selection["name"] + ".joblib")
    if sha(model_file) != selection["model_sha256"]:
        raise ValueError("Selected model mismatch")
    import joblib
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    model = joblib.load(model_file)
    train = pd.read_csv(train_file).rename(columns={"rho": "cell_v"})
    features = protocol["feature_names"]
    x_scale = StandardScaler().fit(train[features].values)
    y_scale = StandardScaler().fit(train[["T"]].values)
    metrics = json.loads((args.benchmark / "test_metrics.json").read_text())
    if metrics["selection_sha256"] != sha(selection_file):
        raise ValueError("Evaluation does not match selection")
    args.output.mkdir(parents=True, exist_ok=False)
    artifact = args.output / "catboost.cbm"
    model.save_model(str(artifact))
    metadata = {"model": "legacy-ann+catboost-v1", "artifact": artifact.name,
                "artifact_sha256": sha(artifact), "feature_names": features,
                "legacy_ann_sha256": protocol["model_sha256"],
                "ann_weight": selection["ann_weight"],
                "scaler": {"mean": x_scale.mean_.tolist(), "scale": x_scale.scale_.tolist(),
                           "target_mean": float(y_scale.mean_[0]), "target_scale": float(y_scale.scale_[0])},
                "interval_radius_C": metrics["interval_radius_C"], "calibration_n": metrics["calibration_n"],
                "interval_caveat": metrics["interval_caveat"],
                "nominal_interval_coverage": protocol["config"]["target_interval_coverage"],
                "protocol_sha256": sha(args.benchmark / "protocol.json"),
                "selection_sha256": sha(selection_file), "data_sha256": protocol["data_sha256"],
                "training_parameters": model.get_params(), "tree_count": model.tree_count_,
                "data_attribution": {"doi": "10.5281/zenodo.5737968", "license": "CC-BY-4.0",
                                     "citation": "Nandy et al., MOFSimplify dataset (2021); Scientific Data 9, 74 (2022)"}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
