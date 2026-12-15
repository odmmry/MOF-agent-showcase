"""General CPU PU-CGCNN worker, with per-candidate graph failure isolation."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path


LEGACY_DOMAIN_WARNING = "原始 PU-CGCNN 权重来自无机晶体训练；其 MOF 预测适用性尚未验证，CLscore 仅作跨领域参考。"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SynthPredictor:
    def __init__(self, runtime, bag=100, pu_reference=None, graph_policy="legacy", allow_diagnostic_reference=False):
        if graph_policy not in {"legacy", "stable-v1"}:
            raise ValueError("Unknown graph policy")
        self.graph_policy = graph_policy
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.runtime = Path(runtime).resolve()
        self.manifest = json.loads((self.runtime / "assets.json").read_text())
        self.runtime_assets_sha256 = hashlib.sha256((self.runtime / "assets.json").read_bytes()).hexdigest()
        if self.manifest.get("revision") != "242a68b1137e1026da0f28843df5c8c25bf59ada":
            raise ValueError("Unrecognized baseline revision; establish model provenance before use")
        if not 1 <= bag <= self.manifest["bag"]:
            raise ValueError("Requested ensemble exceeds prepared models")
        for name, digest in self.manifest["resources"].items():
            if hashlib.sha256((self.runtime / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Synth runtime hash mismatch: " + name)
        self.bag = bag
        self.data = load_module("legacy_pu_data", self.runtime / "mofsynth/cgcnn/data_PU_learning.py")
        self.architecture = load_module("legacy_pu_model", self.runtime / "mofsynth/cgcnn/model_PU_learning.py")
        self.models = None
        self.pu_reference_path = pu_reference
        self.pu_reference = None
        self.pu_reference_error = None
        if pu_reference:
            try:
                if bag != 100:
                    raise ValueError("MOF P/U reference requires the original 100-model ensemble")
                from .pu_reference import PuReference
                self.pu_reference = PuReference(pu_reference, allow_diagnostic=allow_diagnostic_reference)
                if (self.pu_reference.metadata.get("graph_policy") == "stable-v1" and
                        self.pu_reference.metadata.get("backbone_assets_sha256") != self.runtime_assets_sha256):
                    raise ValueError("Stable P/U reference was verified with a different pretrained backbone")
            except Exception as exc:
                self.pu_reference_error = type(exc).__name__ + ": " + str(exc)

    def _models(self, atom_dim, bond_dim):
        if self.models is not None:
            return self.models
        self.models = []
        for index in range(1, self.bag + 1):
            path = self.runtime / "mofsynth/trained_models" / f"checkpoint_bag_{index}.pth.tar"
            checkpoint = self.torch.load(path, map_location="cpu")
            args = checkpoint["args"]
            model = self.architecture.CrystalGraphConvNet(
                atom_dim, bond_dim, atom_fea_len=args["atom_fea_len"], n_conv=args["n_conv"],
                h_fea_len=args["h_fea_len"], n_h=args["n_h"], classification=True)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self.models.append(model)
        return self.models

    def _build_graph(self, cif, work, policy):
        inputs, graphs = work / "inputs", work / "graphs"
        inputs.mkdir(parents=True)
        graphs.mkdir()
        shutil.copyfile(cif, inputs / "candidate.cif")
        input_sha256 = hashlib.sha256((inputs / "candidate.cif").read_bytes()).hexdigest()
        if policy == "stable-v1":
            command = [sys.executable, "-m", "mof_agent.graph_worker", "--runtime", str(self.runtime),
                       "--cif", str(inputs / "candidate.cif"), "--output", str(graphs / "candidate.pickle"), "--policy", policy]
            with (work / "graph.log").open("w") as log:
                process = subprocess.run(command, cwd=Path(__file__).resolve().parent.parent, stdout=log, stderr=log, timeout=180,
                                         env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            if process.returncode:
                raise RuntimeError("Versioned graph worker failed; see graph.log")
            with (graphs / "candidate.pickle").open("rb") as handle:
                return pickle.load(handle), {"policy": policy, "argv": command, "returncode": process.returncode, "input_sha256": input_sha256}
        if policy != "legacy":
            raise ValueError("Unsupported reference graph policy")
        shutil.copyfile(self.runtime / "mofsynth/atom_init.json", inputs / "atom_init.json")
        with (inputs / "id_prop.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["crystal_id", "synthesizable"])
            writer.writerow(["candidate", 0])
        command = [sys.executable, str(self.runtime / "mofsynth/generate_crystal_graph.py"),
                   "--cifs", str(inputs), "--idprop", "id_prop.csv", "--n", "12", "--r", "8", "--f", str(graphs)]
        with (work / "graph.log").open("w") as log:
            process = subprocess.run(command, cwd=work, stdout=log, stderr=log, timeout=180,
                                     env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        if process.returncode or not (graphs / "candidate.pickle").is_file():
            raise RuntimeError("Graph generation failed or skipped input; see graph.log")
        with (graphs / "candidate.pickle").open("rb") as handle:
            return pickle.load(handle), {"policy": policy, "argv": command, "returncode": process.returncode, "input_sha256": input_sha256}

    def _score_graph(self, graph):
        inputs, _, _ = self.data.collate_pool([graph])
        models = self._models(inputs[0].shape[-1], inputs[1].shape[-1])
        with self.torch.no_grad():
            scores = [float(self.torch.exp(model(*inputs))[0, 1]) for model in models]
        if len(scores) != self.bag or any(not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
            raise RuntimeError("Invalid ensemble coverage or scores")
        return scores, inputs

    def predict(self, cif, work):
        import numpy as np
        cif, work = Path(cif).resolve(), Path(work).resolve()
        work.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        result = {"name": cif.stem, "cif_sha256": hashlib.sha256(cif.read_bytes()).hexdigest(),
                  "status": "failed", "model_revision": self.manifest["revision"], "bag": self.bag,
                  "graph_policy": self.graph_policy,
                  "runtime_assets_sha256": self.runtime_assets_sha256,
                  "training_domain": "inorganic_crystals",
                  "mof_predictive_validation": "not_established",
                  "original_model": {"repository": "https://github.com/kaist-amsg/Synthesizability-PU-CGCNN",
                                     "revision": "615dbdba1c3b7a02fd42484aa962061c31155bfd",
                                     "paper_doi": "10.1021/jacs.0c07384"},
                  "score_semantics": "PU crystal-likeness reference score, not calibrated experimental success probability"}
        try:
            graph, result["graph_command"] = self._build_graph(cif, work, self.graph_policy)
            if result["graph_command"]["input_sha256"] != result["cif_sha256"]:
                raise ValueError("Input changed while preparing graph")
            frozen_cif = work / "inputs/candidate.cif"
            scores, inputs = self._score_graph(graph)
            text = (work / "graph.log").read_text()
            result.update(status="success", CLscore=float(np.mean(scores)),
                          ensemble_std=float(np.std(scores, ddof=0)), model_scores=scores,
                          ensemble_std_semantics="Between-model spread, not calibrated confidence",
                          warnings=[LEGACY_DOMAIN_WARNING] + [line.strip() for line in text.splitlines() if "warn" in line.lower() or "skipping" in line.lower()],
                          graph={"atoms": int(inputs[0].shape[0]), "atom_features": int(inputs[0].shape[-1]),
                                 "max_neighbors": 12, "radius_A": 8.0, "policy": self.graph_policy})
            if self.pu_reference_path:
                try:
                    if self.pu_reference_error:
                        raise ValueError(self.pu_reference_error)
                    from pymatgen.core import Structure
                    from pymatgen.io.cif import CifWriter
                    reference_policy = self.pu_reference.metadata.get("graph_policy", "legacy")
                    normalized_reference = reference_policy == "stable-v1"
                    reference_scores = scores
                    if reference_policy != self.graph_policy and not normalized_reference:
                        refwork = work / "reference-input"
                        reference_graph, reference_trace = self._build_graph(frozen_cif, refwork, reference_policy)
                        reference_scores, _ = self._score_graph(reference_graph)
                        (refwork / "ensemble.json").write_text(json.dumps({"model_scores": reference_scores, "bag": self.bag,
                                                                           "graph": reference_trace}, indent=2) + "\n")
                    structure = Structure.from_file(frozen_cif)
                    normalized = Structure(structure.lattice, structure.species, structure.frac_coords, to_unit_cell=True).get_sorted_structure()
                    normalized_path = work / "pu-normalized.cif"
                    normalized_path.write_text(str(CifWriter(normalized, symprec=None)))
                    feature_path = work / "pu-features.json"
                    command = [sys.executable, "-m", "mof_agent.graph_worker", "--runtime", str(self.runtime),
                               "--cif", str(normalized_path), "--output", str(work / "pu-normalized.pickle"),
                               "--features", str(feature_path), "--policy", reference_policy]
                    with (work / "pu-graph.log").open("w") as log:
                        process = subprocess.run(command, cwd=Path(__file__).resolve().parent.parent, stdout=log, stderr=log, timeout=180,
                                                 env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                    if process.returncode:
                        raise RuntimeError("P/U descriptor worker failed; see pu-graph.log")
                    feature_data = json.loads(feature_path.read_text())
                    if feature_data["cif_sha256"] != hashlib.sha256(normalized_path.read_bytes()).hexdigest() or feature_data["graph_policy"] != reference_policy:
                        raise ValueError("P/U descriptor input/policy mismatch")
                    if normalized_reference:
                        # The migrated classifier was fitted with both pooled
                        # descriptors and ensemble inputs from this same CIF.
                        with (work / "pu-normalized.pickle").open("rb") as handle:
                            normalized_graph = pickle.load(handle)
                        reference_scores, _ = self._score_graph(normalized_graph)
                    vector, names = feature_data["features"], feature_data["feature_names"]
                    # Match the frozen batched baseline aggregation used as model input.
                    legacy_inputs = np.asarray(reference_scores, dtype=np.float32)
                    result["mof_pu_reference"] = self.pu_reference.predict(vector, names, float(legacy_inputs.mean()), float(legacy_inputs.std()))
                    result["mof_pu_reference"]["input_graph_policy"] = reference_policy
                    result["mof_pu_reference"]["input_ensemble"] = {"CLscore": float(legacy_inputs.mean()), "ensemble_std": float(legacy_inputs.std()), "bag": self.bag}
                    if normalized_reference:
                        result["mof_pu_reference"]["input_ensemble"]["cif_sha256"] = feature_data["cif_sha256"]
                    result["mof_pu_reference"]["ranking_eligible"] = reference_policy == self.graph_policy and not self.pu_reference.metadata["diagnostic_only"]
                    if self.pu_reference.metadata["diagnostic_only"]:
                        result["mof_pu_reference"]["ranking_caveat"] = "Staged diagnostic artifact; excluded from grading, rules and ranking"
                    elif reference_policy != self.graph_policy:
                        result["mof_pu_reference"]["ranking_caveat"] = "Reference uses a distinct graph policy; displayed as research reference, excluded from the current primary-policy ranking"
                    result["mof_pu_reference"]["normalized_cif_sha256"] = hashlib.sha256(normalized_path.read_bytes()).hexdigest()
                    result["mof_pu_reference"]["normalization"] = "same wrapped-coordinate/sorted-site CIF writer as benchmark; no geometry optimization"
                    if result["mof_pu_reference"]["applicability_domain"]["out_of_domain"]:
                        warning = "MOF P/U 参考模型的描述符超出启发式适用域。"
                        if result["mof_pu_reference"]["ranking_eligible"]:
                            result["warnings"].append(warning)
                        else:
                            result["mof_pu_reference"]["warnings"] = [warning]
                except Exception as exc:
                    result["mof_pu_reference"] = {"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}
                    result["warnings"].append("MOF P/U 参考模型失败；保留原始 CLscore。")
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_seconds"] = time.monotonic() - started
        (work / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--cifs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--bag", type=int, default=100)
    p.add_argument("--pu-reference", type=Path)
    p.add_argument("--graph-policy", choices=["legacy", "stable-v1"], default="legacy")
    args = p.parse_args()
    files = sorted(f for f in args.cifs.iterdir() if f.is_file() and f.suffix.lower() == ".cif")
    if not files:
        p.error("No CIF inputs")
    args.output.mkdir(parents=True, exist_ok=False)
    predictor = SynthPredictor(args.runtime, args.bag, args.pu_reference, args.graph_policy)
    results = []
    for f in files:
        results.append(predictor.predict(f, args.output / f.stem))
        temporary = args.output / "predictions.tmp"
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "predictions.json")
    print(json.dumps([{k: r.get(k) for k in ["name", "status", "CLscore", "bag", "error"]} for r in results], indent=2))
    if any(r["status"] != "success" or (args.pu_reference and r.get("mof_pu_reference", {}).get("status") != "success") for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
