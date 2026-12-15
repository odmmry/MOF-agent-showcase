"""Hash-checked P/U reference inference, separate from experimental success probability."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .pu_features import feature_schema_hash


class PuReference:
    def __init__(self, root, allow_diagnostic=False):
        self.root = Path(root).resolve()
        metadata_bytes = (self.root / "metadata.json").read_bytes()
        self.metadata_sha256 = hashlib.sha256(metadata_bytes).hexdigest()
        self.metadata = json.loads(metadata_bytes)
        meta = self.metadata
        if meta.get("graph_policy", "legacy") not in {"legacy", "stable-v1"}:
            raise ValueError("Unsupported frozen P/U graph policy")
        if meta["diagnostic_only"] and not allow_diagnostic:
            raise ValueError("This P/U artifact is diagnostic-only and cannot be deployed")
        if meta.get("experimental_probability") is not False or meta["schema_version"] != 1:
            raise ValueError("Unsupported P/U score semantics or artifact version")
        if meta["base_feature_schema_sha256"] != feature_schema_hash(meta["base_feature_names"]):
            raise ValueError("P/U feature schema hash mismatch")
        expected_names = meta["base_feature_names"] + (["legacy_CLscore", "legacy_ensemble_std"] if meta["include_legacy_features"] else [])
        if meta["model_feature_names"] != expected_names or "domain.npz" not in meta["resources_sha256"]:
            raise ValueError("P/U input layout or domain resource missing")
        if not isinstance(meta["domain_threshold"], (int, float)) or not math.isfinite(meta["domain_threshold"]) or meta["domain_threshold"] < 0:
            raise ValueError("Invalid P/U applicability threshold")
        for name, expected in meta["resources_sha256"].items():
            if Path(name).name != name or hashlib.sha256((self.root / name).read_bytes()).hexdigest() != expected:
                raise ValueError("P/U artifact resource path/hash mismatch")
        if meta.get("graph_policy", "legacy") == "stable-v1":
            from .pu_migration import verify_stable_artifact
            try:
                verify_stable_artifact(meta, self.root)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("Malformed stable migration proof") from exc
        weight = meta["legacy_weight"]
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not 0 <= weight <= 1:
            raise ValueError("Invalid legacy blend weight")
        if meta["model_type"] == "catboost":
            from catboost import CatBoostClassifier
            self.models = []
            for name in meta["model_files"]:
                if name not in meta["resources_sha256"]:
                    raise ValueError("Unhashed model resource")
                model = CatBoostClassifier()
                model.load_model(str(self.root / name))
                self.models.append(model)
            if not 1 <= len(self.models) <= 100:
                raise ValueError("Invalid P/U ensemble size")
        elif meta["model_type"] == "logistic":
            dimension = len(meta["model_feature_names"])
            model = meta["logistic"]
            self.logistic_arrays = {key: np.asarray(model[key], dtype=float) for key in ["mean", "scale", "coef"]}
            if any(array.shape != (dimension,) or not np.isfinite(array).all() for array in self.logistic_arrays.values()):
                raise ValueError("Invalid logistic coefficient dimension or values")
            if not (self.logistic_arrays["scale"] > 0).all() or isinstance(model["intercept"], bool) or not isinstance(model["intercept"], (int, float)) or not math.isfinite(model["intercept"]):
                raise ValueError("Invalid logistic scaling or intercept")
        else:
            raise ValueError("Unknown P/U model type")
        with np.load(self.root / "domain.npz", allow_pickle=False) as data:
            self.domain_mean, self.domain_scale, self.train_scaled = (data[k].copy() for k in ["mean", "scale", "train_scaled"])
        dimension = len(meta["model_feature_names"])
        if self.train_scaled.ndim != 2 or not len(self.train_scaled) or self.train_scaled.shape[1] != dimension or self.domain_mean.shape != (dimension,) or self.domain_scale.shape != (dimension,):
            raise ValueError("P/U applicability-domain dimension mismatch")
        if not all(np.isfinite(x).all() for x in [self.domain_mean, self.domain_scale, self.train_scaled]) or not (self.domain_scale > 0).all():
            raise ValueError("Invalid P/U applicability-domain values")

    def predict(self, features, feature_names, legacy_score, legacy_std):
        meta = self.metadata
        if feature_names != meta["base_feature_names"]:
            raise ValueError("Input descriptor schema does not match P/U model")
        legacy = np.array([legacy_score, legacy_std], dtype=float)
        if not np.isfinite(legacy).all() or not 0 <= legacy[0] <= 1 or legacy[1] < 0:
            raise ValueError("Invalid legacy scores for P/U model")
        x = np.asarray(features, dtype=float)
        if x.shape != (len(feature_names),) or not np.isfinite(x).all():
            raise ValueError("Invalid P/U descriptor vector")
        if meta["include_legacy_features"]:
            legacy_features = legacy
            if meta.get("legacy_feature_decimal_places") is not None:
                legacy_features = np.round(legacy_features, meta["legacy_feature_decimal_places"])
            x = np.concatenate([x, legacy_features])
        if len(x) != len(meta["model_feature_names"]):
            raise ValueError("P/U model input dimension mismatch")
        if meta["model_type"] == "catboost":
            raw = float(np.mean([m.predict_proba(x.reshape(1, -1))[0, 1] for m in self.models]))
        else:
            model = meta["logistic"]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scaled = (x - self.logistic_arrays["mean"]) / self.logistic_arrays["scale"]
                z = float(scaled @ self.logistic_arrays["coef"] + model["intercept"])
            if not math.isfinite(z):
                raise ValueError("Nonfinite logistic decision value")
            raw = float(1 / (1 + np.exp(-z))) if z >= 0 else float(np.exp(z) / (1 + np.exp(z)))
        score = (1 - meta["legacy_weight"]) * raw + meta["legacy_weight"] * legacy_score
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Nonfinite or out-of-range P/U reference score")
        with np.errstate(over="ignore", invalid="ignore"):
            query = (x - self.domain_mean) / self.domain_scale
            distances = np.sqrt(np.mean((self.train_scaled - query) ** 2, axis=1))
        if not np.isfinite(distances).all():
            raise ValueError("P/U applicability distance overflow")
        k = min(5, len(distances))
        distance = float(np.mean(np.partition(distances, k - 1)[:k]))
        return {"status": "success", "score": float(score), "raw_model_score": raw,
                "experimental_probability": False,
                "score_semantics": "Reported/hypothetical MOF P/U reference, not calibrated experimental success probability",
                "validation_scope": meta["validation_scope"], "model_sha256": meta["resources_sha256"],
                "metadata_sha256": self.metadata_sha256,
                "training_manifest_sha256": meta["manifest_sha256"], "diagnostic_only": meta["diagnostic_only"],
                "applicability_domain": {"distance_5nn_standardized_rms": distance,
                    "training_LOO95_threshold": meta["domain_threshold"], "out_of_domain": distance > meta["domain_threshold"],
                    "meaning": "Heuristic descriptor distance, not calibrated confidence"},
                "preprocessing_match": "not independently verifiable from an arbitrary CIF",
                "limitations": meta["limitations"] + (["Aggregate validation U budget does not bound individual metal-subgroup selection rates or calibrate a source probability"]
                                                       if meta.get("graph_policy") == "stable-v1" else [])}
