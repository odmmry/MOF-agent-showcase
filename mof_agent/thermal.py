"""Strict CIF -> Zeo++/RAC -> legacy thermal ANN adapter.

Numerical preprocessing follows the pinned MOFSimplify extension. Unlike that
extension, failed geometry commands and missing model features never yield a
successful prediction. Heavy dependencies are imported only in the worker.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path


EXPERIMENTAL_SAMPLING_WARNING = "Experimental Zeo++ sampling compatibility profile; not a demonstrated accuracy improvement"
RAC_FAILURE_MESSAGES = {
    "Large primitive cell.": "primitive cell exceeds the descriptor tool's size limit",
    "Atomic overlap.": "descriptor tool detected atomic overlap",
    "No metal found.": "descriptor tool could not identify a metal site",
    "Solvent molecules.": "descriptor tool flagged solvent molecules",
    "No linkers were identified.": "descriptor tool could not identify linkers",
    "Only zero or one total linkers identified.": "descriptor tool identified fewer than two linkers",
}
RAC_GRAPH_INDEX_ERROR = re.compile(r"^IndexError: index (\d+) is out of bounds for axis 0 with size (\d+)$", re.MULTILINE)


class DescriptorError(RuntimeError):
    pass


class NativeGeometryError(DescriptorError):
    def __init__(self, phase, returncode, volume_check=None, log_path=None):
        explanation = "; Voronoi volume consistency check failed" if volume_check else ""
        super().__init__(f"Zeo++ {phase} failed (returncode={returncode}){explanation}; see {phase}.log")
        self.phase = phase
        self.returncode = returncode
        self.volume_check = volume_check
        self.log_path = log_path


def rac_failure_reason(work, input_stem):
    """Read a known molSimplify message for the current candidate's RAC run."""
    prefix = f"Failed to featurize {input_stem}: "
    try:
        with (work / "FailedStructures.log").open(encoding="utf-8", errors="replace") as log:
            reasons = [RAC_FAILURE_MESSAGES.get(line.strip()[len(prefix):])
                       for line in log if line.startswith(prefix)]
    except OSError:
        return None
    return next((reason for reason in reversed(reasons) if reason), None)


def symmetric_rac_input(cif, log):
    """Recover only an ordered full cell after the known asymmetric-site graph error."""
    message = log.read_text(encoding="utf-8", errors="replace")
    match = RAC_GRAPH_INDEX_ERROR.search(message)
    if match is None or "molSimplify/Classes/mol3D.py" not in message or "in getBondedAtomsSmart" not in message:
        return None
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifFile

    blocks = CifFile.from_file(cif).data
    if len(blocks) != 1:
        return None
    record = next(iter(blocks.values())).data
    operations = record.get("_space_group_symop_operation_xyz") or record.get("_symmetry_equiv_pos_as_xyz")
    sites = record.get("_atom_site_fract_x")
    index, graph_size = map(int, match.groups())
    if (not isinstance(operations, list) or len(operations) <= 1 or
            not isinstance(sites, list) or len(sites) != graph_size or not graph_size <= index < 2000):
        return None
    structure = Structure.from_file(cif)
    if structure.is_ordered and index < len(structure) <= 2000:
        return structure
    return None


def run_rac(cif, directory):
    command = [sys.executable, str(Path(__file__).with_name("rac_worker.py")),
               "--cif", str(cif), "--output", str(directory)]
    with (directory / "rac.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=log, timeout=180)
    return {"argv": command, "returncode": completed.returncode}


def number(text, label):
    match = re.search(r"(?<![A-Za-z0-9_])" + re.escape(label) + r":\s*([-+0-9.eE]+)", text)
    if not match:
        raise DescriptorError("Missing Zeo++ field: " + label)
    value = float(match.group(1))
    if not math.isfinite(value):
        raise DescriptorError("Non-finite Zeo++ field: " + label)
    return value


def native_volume_check(log):
    """Recognize the pinned Zeo++ diagnostics immediately preceding its abort."""
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 4096))
        tail = handle.read().decode("utf-8", errors="replace").rstrip()
    match = re.search(
        r"^Volume check:\s*\n\s*Total domain volume\s*=\s*([-+0-9.eE]+)\n"
        r"\s*Total Voronoi volume\s*=\s*([-+0-9.eE]+)\nExiting\.\.\.\s*\n"
        r"NOTICE: calling abort\(\)$", tail, re.MULTILINE)
    if match is None or match.end() != len(tail):
        return None
    try:
        domain, voronoi = map(float, match.groups())
    except ValueError:
        return None
    if not all(math.isfinite(v) and v >= 0 for v in (domain, voronoi)) or domain <= 0 or domain == voronoi:
        return None
    return {"domain_volume_A3": domain, "voronoi_volume_A3": voronoi}


def geometry(executable, cif, work):
    paths = {name: work / (name + ".txt") for name in ("pd", "sa", "pov")}
    jobs = [("pd", ["-ha", "-res"]),
            ("sa", ["-ha", "-sa", "1.86", "1.86", "10000"]),
            ("pov", ["-ha", "-volpo", "1.86", "1.86", "10000"])]
    commands = []
    for name, flags in jobs:
        command = [str(executable), *flags, str(paths[name]), str(cif)]
        log_path = work / (name + ".log")
        with log_path.open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=log, timeout=120)
        commands.append({"argv": command, "returncode": result.returncode})
        (work / "geometry_commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if result.returncode or not paths[name].is_file() or not paths[name].stat().st_size:
            volume_check = native_volume_check(log_path) if result.returncode == -6 else None
            raise NativeGeometryError(name, result.returncode, volume_check, log_path)
    parts = paths["pd"].read_text().split()
    if len(parts) < 4:
        raise DescriptorError("Malformed Zeo++ pore diameter output")
    di, df, dif = map(float, parts[-3:])
    sa = paths["sa"].read_text()
    pov = paths["pov"].read_text()
    output = {"Di": di, "Df": df, "Dif": dif,
              "VSA": number(sa, "ASA_m^2/cm^3"), "GSA": number(sa, "ASA_m^2/g"),
              "cell_v": number(pov, "Unitcell_volume"),
              "POAV": number(pov, "POAV_A^3"), "PONAV": number(pov, "PONAV_A^3"),
              "POAV_vol_frac": number(pov, "POAV_Volume_fraction"),
              "PONAV_vol_frac": number(pov, "PONAV_Volume_fraction"),
              "GPOAV": number(pov, "POAV_cm^3/g"), "GPONAV": number(pov, "PONAV_cm^3/g")}
    density = number(pov, "Density")
    if density <= 0 or output["cell_v"] <= 0:
        raise DescriptorError("Non-positive density or cell volume")
    output["VPOV"] = output["POAV_vol_frac"] + output["PONAV_vol_frac"]
    output["GPOV"] = output["VPOV"] / density
    if any(not math.isfinite(x) or x < 0 for x in output.values()):
        raise DescriptorError("Invalid geometric descriptor value")
    if output["VPOV"] > 1.001:
        raise DescriptorError("Pore volume fraction exceeds one")
    return output


def map_rac_name(name):
    if name.startswith("f-sbu-"):
        return "f-" + name[len("f-sbu-"):] + "-all"
    if name.startswith("f-link-"):
        return "f-lig-" + name[len("f-link-"):]
    if re.match(r"^(?:D_)?(?:lc|func|mc)-", name) and not name.endswith("-all"):
        return name + "-all"
    return name


def require_features(features, names):
    missing = [name for name in names if name not in features or not math.isfinite(features[name])]
    if missing:
        raise DescriptorError("Missing/non-finite model features: " + ", ".join(missing))
    return [features[name] for name in names]


class ThermalPredictor:
    def __init__(self, runtime, enhancement=None):
        import numpy as np
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
        self.runtime = Path(runtime).resolve()
        manifest = json.loads((self.runtime / "assets.json").read_text())
        for name, expected in manifest["resources"].items():
            if hashlib.sha256((self.runtime / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Runtime asset checksum mismatch: " + name)
        self.names = json.loads((self.runtime / "feature_names.json").read_text())
        ann = self.runtime / "model/thermal/ANN"
        train = pd.read_csv(ann / "train.csv")
        self.x_scaler = StandardScaler().fit(train[self.names].values)
        self.y_scaler = StandardScaler().fit(train["T"].values.reshape(-1, 1))
        self.model = tf.keras.models.load_model(ann / "final_model_T_few_epochs.h5", compile=False)
        if self.model.input_shape[-1] != len(self.names):
            raise ValueError("Model/feature-order dimensionality mismatch")
        self.train_features = train[self.names].values
        self.training_ids = train["CoRE_name"].tolist()
        self.training_targets = train["T"].tolist()
        from sklearn.neighbors import NearestNeighbors
        normalized_train = self.x_scaler.transform(self.train_features)
        self.normalized_train = normalized_train
        neighbors = NearestNeighbors(n_neighbors=6).fit(normalized_train)
        loo_distances = neighbors.kneighbors(normalized_train)[0][:, 5] / np.sqrt(len(self.names))
        self.domain_threshold = float(np.quantile(loo_distances, 0.95))
        self.np, self.pd, self.manifest = np, pd, manifest
        self.enhancement = None
        if enhancement:
            from catboost import CatBoostRegressor
            enhancement = Path(enhancement).resolve()
            config = json.loads((enhancement / "metadata.json").read_text())
            artifact = (enhancement / config["artifact"]).resolve()
            if artifact.parent != enhancement:
                raise ValueError("Model artifact must be inside enhancement directory")
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != config["artifact_sha256"]:
                raise ValueError("Enhancement model hash mismatch")
            if config["feature_names"] != self.names or config["legacy_ann_sha256"] != manifest["resources"]["model/thermal/ANN/final_model_T_few_epochs.h5"]:
                raise ValueError("Enhancement feature order or legacy ANN mismatch")
            if not 0 <= config["ann_weight"] <= 1 or not math.isfinite(config["interval_radius_C"]) or config["interval_radius_C"] <= 0:
                raise ValueError("Invalid enhancement blend/calibration")
            self.boost = CatBoostRegressor()
            self.boost.load_model(str(artifact))
            self.enhancement = config

    def predict_vector(self, vector):
        scaled = self.x_scaler.transform(vector)
        raw = self.model(scaled.astype(self.np.float32), training=False).numpy()
        legacy = float(self.y_scaler.inverse_transform(raw)[0, 0])
        if not self.enhancement:
            return legacy, legacy, None
        config = self.enhancement
        scaler = config["scaler"]
        scaled = (vector - self.np.asarray(scaler["mean"])) / self.np.asarray(scaler["scale"])
        raw = self.model(scaled.astype(self.np.float32), training=False).numpy()
        ann = float(raw[0, 0]) * scaler["target_scale"] + scaler["target_mean"]
        boost = float(self.boost.predict(vector)[0])
        combined = config["ann_weight"] * ann + (1 - config["ann_weight"]) * boost
        return combined, legacy, {"ann_C": ann, "catboost_C": boost, "ann_weight": config["ann_weight"]}

    def write_verified_p1(self, structure, output):
        from pymatgen.core import Structure
        from .cif_native import native_cif_text

        output.write_text(native_cif_text(structure))
        restored = Structure.from_file(output)
        if (restored.composition != structure.composition or len(restored) != len(structure) or
                not self.np.allclose(restored.lattice.matrix, structure.lattice.matrix, atol=1e-10, rtol=0) or
                not self.np.allclose(restored.frac_coords, structure.frac_coords, atol=1e-12, rtol=0) or
                [s.specie.symbol for s in structure] != [s.specie.symbol for s in restored]):
            raise DescriptorError("Native CIF serialization did not preserve structure")

    def predict(self, cif, work):
        cif, work = Path(cif).resolve(), Path(work).resolve()
        work.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        result = {"name": cif.stem, "cif_sha256": hashlib.sha256(cif.read_bytes()).hexdigest(),
                  "status": "failed", "feature_count": len(self.names), "matched_features": 0,
                  "model_revision": self.manifest["revision"],
                  "zeopp_source": self.manifest["zeopp_source"],
                  "geometry_random_policy": self.manifest.get("random_policy", {"name": "platform-native", "experimental": False})}
        try:
            tool_cif, rac_work = cif, work
            try:
                geo = geometry(self.runtime / "bin/network", cif, work)
            except NativeGeometryError as exc:
                if exc.returncode != 2:
                    raise
                # The pinned reader rejects legal wrapped CIF loop rows. Retry
                # only its parse-error exit, preserving coordinates, not failures
                # of the geometric algorithm or missing model descriptors.
                from pymatgen.core import Structure
                structure = Structure.from_file(cif)
                tool_cif = work / "native-input.cif"
                self.write_verified_p1(structure, tool_cif)
                native_work = work / "native-geometry"
                native_work.mkdir()
                result["input_preprocessing"] = {"kind": "native_parse_retry",
                                                 "policy": "one-atom-per-line P1 CIF, original geometry preserved",
                                                 "tool_cif": "native-input.cif", "original_geometry_log": exc.phase + ".log",
                                                 "trigger": str(exc), "original_cif_sha256": result["cif_sha256"],
                                                 "tool_cif_sha256": hashlib.sha256(tool_cif.read_bytes()).hexdigest(), "status": "attempted"}
                geo = geometry(self.runtime / "bin/network", tool_cif, native_work)
                result["input_preprocessing"]["status"] = "geometry_success"
            result["rac_command"] = run_rac(tool_cif, rac_work)
            if result["rac_command"]["returncode"] and tool_cif == cif:
                structure = symmetric_rac_input(cif, work / "rac.log")
                if structure is not None:
                    # Keep the failed attempt separate. Geometry and RAC must
                    # describe the same full cell for this retry.
                    rac_work = work / "expanded-cell"
                    rac_work.mkdir()
                    tool_cif = rac_work / "native-input.cif"
                    self.write_verified_p1(structure, tool_cif)
                    result["input_preprocessing"] = {
                        "kind": "rac_symmetry_expansion", "policy": "Equivalent full-cell P1 serialization",
                        "trigger": "molSimplify graph index exceeds the asymmetric-site table",
                        "original_cif_sha256": result["cif_sha256"],
                        "tool_cif_sha256": hashlib.sha256(tool_cif.read_bytes()).hexdigest(),
                        "original_rac_returncode": result["rac_command"]["returncode"], "original_rac_log": "rac.log",
                        "tool_cif": "expanded-cell/native-input.cif", "full_cell_sites": len(structure),
                        "status": "attempted",
                    }
                    geo = geometry(self.runtime / "bin/network", tool_cif, rac_work)
                    result["input_preprocessing"]["status"] = "geometry_success"
                    result["rac_command"] = run_rac(tool_cif, rac_work)
            if result["rac_command"]["returncode"]:
                reason = rac_failure_reason(rac_work, tool_cif.stem)
                detail = f"; molSimplify {reason}" if reason else ""
                log = (rac_work / "rac.log").relative_to(work)
                raise DescriptorError(f"RAC worker failed (returncode={result['rac_command']['returncode']}){detail}; see {log}")
            result["warnings"] = [line.strip() for line in (rac_work / "rac.log").read_text().splitlines()
                                  if "warning" in line.lower() or "failed to" in line.lower()]
            if result["geometry_random_policy"].get("experimental"):
                result["warnings"].append(EXPERIMENTAL_SAMPLING_WARNING)
            features = dict(geo)
            for name in ["lc_descriptors.csv", "sbu_descriptors.csv", "linker_descriptors.csv"]:
                frame = self.pd.read_csv(rac_work / name).select_dtypes(include=[self.np.number])
                for column in frame.columns:
                    mapped = map_rac_name(column)
                    if mapped not in features:
                        features[mapped] = float(frame[column].mean())
            result["matched_features"] = sum(k in features and math.isfinite(features[k]) for k in self.names)
            vector = self.np.asarray([require_features(features, self.names)])
            if rac_work != work:
                result["input_preprocessing"]["status"] = "descriptors_success"
            scaled = self.x_scaler.transform(vector)
            temperature, legacy, components = self.predict_vector(vector)
            if not math.isfinite(temperature):
                raise DescriptorError("Non-finite model prediction")
            result.update(status="success", thermal_stability_C=temperature,
                          features={k: features[k] for k in self.names}, imputed_features=[],
                          geometry=geo)
            result["legacy_thermal_stability_C"] = legacy
            result["model"] = self.enhancement["model"] if self.enhancement else "legacy-ann"
            result["model_components"] = components
            distances = self.np.sqrt(self.np.mean((self.normalized_train - scaled) ** 2, axis=1))
            nearest = self.np.argsort(distances)[:5]
            distance = float(distances[nearest[-1]])
            result["applicability_domain"] = {
                "method": "fifth-neighbor RMS distance in standardized training features",
                "distance": distance, "training_leave_one_out_95pct": self.domain_threshold,
                "out_of_domain": distance > self.domain_threshold,
                "caveat": "Heuristic applicability flag, not calibrated prediction confidence"}
            result["uncertainty"] = {"calibrated_interval": None,
                                     "reason": "Legacy ANN has no independently calibrated interval in this adapter"}
            if self.enhancement:
                radius = self.enhancement["interval_radius_C"]
                result["uncertainty"] = {"empirical_interval_C": [temperature - radius, temperature + radius],
                                         "nominal_coverage": self.enhancement["nominal_interval_coverage"],
                                         "calibration_n": self.enhancement["calibration_n"],
                                         "caveat": self.enhancement["interval_caveat"]}
                result["enhancement_provenance"] = {k: self.enhancement[k] for k in
                                                    ["artifact_sha256", "protocol_sha256", "selection_sha256"]}
                if self.enhancement.get("reconstruction_provenance"):
                    result["reconstruction_provenance"] = self.enhancement["reconstruction_provenance"]
            result["nearest_training_cases"] = [
                {"id": self.training_ids[i], "distance_standardized_rms": float(distances[i]),
                 "thermal_stability_C": float(self.training_targets[i]),
                 "largest_standardized_differences": [
                     {"feature": self.names[j], "candidate_value": float(vector[0, j]),
                      "case_value": float(self.train_features[i, j]),
                      "absolute_standardized_difference": float(abs(scaled[0, j] - self.normalized_train[i, j]))}
                     for j in self.np.argsort(abs(scaled[0] - self.normalized_train[i]))[-3:][::-1]],
                 "comparison_caveat": "Descriptor similarity does not establish identical metal nodes, linkers, topology or synthesis conditions"}
                for i in nearest]
        except Exception as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if isinstance(exc, NativeGeometryError):
                result["geometry_failure"] = {"stage": exc.phase, "returncode": exc.returncode}
                if exc.log_path is not None:
                    result["geometry_failure"]["log_path"] = exc.log_path.relative_to(work).as_posix()
                if exc.volume_check:
                    result["geometry_failure"].update(reason="voronoi_volume_consistency", **exc.volume_check)
            for field in ["thermal_stability_C", "legacy_thermal_stability_C", "model_components", "uncertainty"]:
                result.pop(field, None)
        result["elapsed_seconds"] = time.monotonic() - started
        (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--cifs", required=True, type=Path)
    parser.add_argument("--variant-cifs", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--enhancement", type=Path)
    args = parser.parse_args()
    files = sorted(args.cifs.glob("*.cif"))
    if not files:
        parser.error("No CIF files in input directory")
    if args.variant_cifs is not None:
        files.extend(sorted(args.variant_cifs.glob("*.cif")))
        if len({path.stem for path in files}) != len(files):
            parser.error("Original and variant CIF names must be distinct")
    args.output.mkdir(parents=True, exist_ok=False)
    predictor = ThermalPredictor(args.runtime, args.enhancement)
    results = []
    for path in files:
        results.append(predictor.predict(path, args.output / path.stem))
        temporary = args.output / "predictions.tmp"
        temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "predictions.json")
    print(json.dumps([{k: r.get(k) for k in ["name", "status", "thermal_stability_C", "matched_features", "feature_count", "error"]} for r in results], indent=2))
    if any(r["status"] != "success" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
