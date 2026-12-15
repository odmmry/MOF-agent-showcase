"""Fit/select without test labels, then separately evaluate a frozen selection."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family(name):
    match = re.match(r"^([A-Za-z]{6})(?:\d|_|$)", name)
    return match.group(1).upper() if match else name


def load_data(data, runtime):
    import numpy as np
    import pandas as pd
    features = json.loads((runtime / "feature_names.json").read_text())
    frames = {}
    for name in ["train", "val", "test"]:
        frame = pd.read_csv(data / "models/thermal" / (name + ".csv"))
        # Zenodo's legacy rho column contains cell volume; the official README
        # correction and current GitHub train.csv identify it as cell_v.
        if "cell_v" not in frame:
            frame = frame.rename(columns={"rho": "cell_v"})
        if frame.CoRE_name.duplicated().any() or not np.isfinite(frame[features + ["T"]].values).all():
            raise ValueError("Duplicate IDs or non-finite benchmark features/targets")
        frames[name] = frame
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if set(frames[a].CoRE_name) & set(frames[b].CoRE_name):
            raise ValueError("Official split ID overlap")
    return features, frames


def fingerprint(frame, features):
    import numpy as np
    # Detect identical numerical representations independently of IDs.
    return [hashlib.sha256(np.asarray(row, dtype="<f8").tobytes()).hexdigest()
            for row in frame[features].to_numpy()]


def split_manifest(frames, features, config):
    train, val, test = [frames[k] for k in ["train", "val", "test"]]
    families = set(train.CoRE_name.map(family))
    train_hashes = set(fingerprint(train, features))
    clean_val = [name for name, digest in zip(val.CoRE_name, fingerprint(val, features))
                 if family(name) not in families and digest not in train_hashes]
    ordered = sorted(clean_val, key=lambda name: hashlib.sha256((str(config["seed"]) + name).encode()).hexdigest())
    cut = int(len(ordered) * config["selection_fraction_of_clean_validation"])
    development_families = families | set(val.CoRE_name.map(family))
    development_hashes = train_hashes | set(fingerprint(val, features))
    excluded = []
    clean_test = []
    for name, digest in zip(test.CoRE_name, fingerprint(test, features)):
        reasons = []
        if family(name) in development_families:
            reasons.append("CSD_base_refcode_in_development")
        if digest in development_hashes:
            reasons.append("identical_feature_vector_in_development")
        if reasons:
            excluded.append({"id": name, "reasons": reasons})
        else:
            clean_test.append(name)
    return {"train": train.CoRE_name.tolist(), "selection": ordered[:cut],
            "calibration": ordered[cut:], "official_test": test.CoRE_name.tolist(),
            "primary_test": clean_test, "excluded_test": excluded,
            "excluded_validation": [n for n in val.CoRE_name if n not in clean_val],
            "limitation": "Base-refcode/identical-feature filtering is not proof of topology/DOI-level independence"}


def ann_model(runtime, train, features):
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.keras.models.load_model(runtime / "model/thermal/ANN/final_model_T_few_epochs.h5", compile=False)
    x_scale = StandardScaler().fit(train[features].values)
    y_scale = StandardScaler().fit(train[["T"]].values)

    def predict(frame):
        x = x_scale.transform(frame[features].values).astype("float32")
        return y_scale.inverse_transform(model(x, training=False).numpy()).reshape(-1)
    return predict


def fit(args):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error
    from catboost import CatBoostRegressor
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    features, frames = load_data(args.data, args.runtime)
    manifest = split_manifest(frames, features, config)
    protocol = {"config": config, "feature_names": features, "splits": manifest,
                "data_sha256": {n: sha(args.data / "models/thermal" / (n + ".csv")) for n in frames},
                "model_sha256": sha(args.runtime / "model/thermal/ANN/final_model_T_few_epochs.h5"),
                "config_sha256": sha(args.config), "script_sha256": sha(__file__)}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = frames["train"]
    selection = frames["val"].set_index("CoRE_name").loc[manifest["selection"]].reset_index()
    x, y = train[features].values, train["T"].values
    xv, yv = selection[features].values, selection["T"].values
    ann = ann_model(args.runtime, train, features)
    ann_pred = ann(selection)
    baseline_mae = float(mean_absolute_error(yv, ann_pred))
    scores = [{"name": "legacy_ann", "MAE_C": baseline_mae, "ann_weight": 1.0}]
    print("selection legacy ANN MAE:", baseline_mae, "n:", len(selection), flush=True)
    (args.output / "models").mkdir()
    for item in config["candidates"]:
        spec = dict(item)
        name, kind = spec.pop("name"), spec.pop("kind")
        if kind == "extra_trees":
            model = ExtraTreesRegressor(**spec, random_state=config["seed"], n_jobs=4)
        elif kind == "hist":
            model = HistGradientBoostingRegressor(**spec, random_state=config["seed"], early_stopping=False)
        else:
            model = CatBoostRegressor(**spec, random_seed=config["seed"], thread_count=4,
                                      allow_writing_files=False, verbose=False)
        if kind == "catboost":
            model.fit(x, y, eval_set=(xv, yv), early_stopping_rounds=200, verbose=False)
        else:
            model.fit(x, y)
        joblib.dump(model, args.output / "models" / (name + ".joblib"))
        pred = model.predict(xv)
        for weight in config["ann_blend_weights"]:
            blended = weight * ann_pred + (1 - weight) * pred
            scores.append({"name": name, "kind": kind, "MAE_C": float(mean_absolute_error(yv, blended)),
                           "ann_weight": weight})
        print(name, "best selection MAE:", min(s["MAE_C"] for s in scores if s["name"] == name), flush=True)
        (args.output / "validation_scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    best = min(scores, key=lambda s: s["MAE_C"])
    best = dict(best, protocol_sha256=sha(args.output / "protocol.json"),
                model_sha256=sha(args.output / "models" / (best["name"] + ".joblib")) if best["name"] != "legacy_ann" else protocol["model_sha256"],
                test_evaluated=False)
    # This file is written before any test prediction or test metric is computed.
    (args.output / "selection.json").write_text(json.dumps(best, indent=2) + "\n")
    print("FROZEN SELECTION", json.dumps(best), flush=True)


def evaluate(args):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text())
    protocol = json.loads((args.output / "protocol.json").read_text())
    if selection["protocol_sha256"] != sha(args.output / "protocol.json"):
        raise ValueError("Frozen protocol changed")
    if (args.output / "test_metrics.json").exists():
        raise FileExistsError("Test already evaluated; do not overwrite evidence")
    features, frames = load_data(args.data, args.runtime)
    if features != protocol["feature_names"]:
        raise ValueError("Feature order changed")
    for name, digest in protocol["data_sha256"].items():
        if sha(args.data / "models/thermal" / (name + ".csv")) != digest:
            raise ValueError("Dataset changed after model selection")
    if sha(args.runtime / "model/thermal/ANN/final_model_T_few_epochs.h5") != protocol["model_sha256"]:
        raise ValueError("Legacy ANN changed")
    ann = ann_model(args.runtime, frames["train"], features)
    if selection["name"] == "legacy_ann":
        def predict(frame):
            return ann(frame)
    else:
        path = args.output / "models" / (selection["name"] + ".joblib")
        if sha(path) != selection["model_sha256"]:
            raise ValueError("Selected model changed")
        model = joblib.load(path)
        def predict(frame):
            weight = selection["ann_weight"]
            return weight * ann(frame) + (1 - weight) * model.predict(frame[features].values)
    calibration = frames["val"].set_index("CoRE_name").loc[protocol["splits"]["calibration"]].reset_index()
    errors = np.abs(calibration["T"].values - predict(calibration))
    level = min(1.0, math.ceil((len(errors) + 1) * protocol["config"]["target_interval_coverage"]) / len(errors))
    radius = float(np.quantile(errors, level, method="higher"))
    test = frames["test"]
    old, new = ann(test), predict(test)
    results = {}
    masks = {"official_test": np.ones(len(test), dtype=bool),
             "primary_test": test.CoRE_name.isin(protocol["splits"]["primary_test"]).values}
    for subset, mask in masks.items():
        truth = test["T"].values[mask]
        def metrics(pred):
            return {"MAE_C": float(mean_absolute_error(truth, pred)),
                    "RMSE_C": float(np.sqrt(mean_squared_error(truth, pred))),
                    "R2": float(r2_score(truth, pred)), "coverage": 1.0}
        before, after = metrics(old[mask]), metrics(new[mask])
        delta = np.abs(truth - old[mask]) - np.abs(truth - new[mask])
        rng = np.random.default_rng(protocol["config"]["seed"])
        boot = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(2000)])
        results[subset] = {"n": len(truth), "baseline": before, "selected": after,
                           "MAE_reduction_C": float(delta.mean()),
                           "paired_bootstrap_95pct_CI": np.quantile(boot, [.025, .975]).tolist(),
                           "empirical_interval_coverage": float((np.abs(truth - new[mask]) <= radius).mean())}
    export = pd.DataFrame({"id": test.CoRE_name, "target_C": test["T"], "legacy_ann_C": old,
                           "selected_C": new, "interval_low_C": new - radius, "interval_high_C": new + radius,
                           "in_primary_test": masks["primary_test"]})
    export.to_csv(args.output / "test_predictions.csv", index=False)
    report = {"selection_sha256": sha(selection_path), "results": results,
              "calibration_n": len(errors), "interval_radius_C": radius,
              "interval_caveat": "Empirical interval; ANN early stopping used original validation, so no independence guarantee for ANN blends",
              "test_script_sha256": sha(__file__)}
    (args.output / "test_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "evaluate"])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/thermal_benchmark.json"))
    args = p.parse_args()
    (fit if args.stage == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
