"""Label-free pooled crystal-graph descriptors for a MOF P/U reference model."""
import hashlib
import json
from pathlib import Path

import numpy as np


FEATURE_VERSION = "pooled-cgcnn-v1"


def graph_from_cif(path, runtime, name, neighbor_policy="legacy"):
    """Reproduce the legacy graph parameters; keep failures per candidate."""
    import torch
    from pymatgen.core import Structure
    from .synth import load_module
    legacy = load_module("legacy_graph_features", Path(runtime) / "mofsynth/generate_crystal_graph.py")
    initializer = legacy.AtomCustomJSONInitializer(str(Path(runtime) / "mofsynth/atom_init.json"))
    distance = legacy.GaussianDistance(dmin=0, dmax=8, step=.2)
    s = Structure.from_file(path)
    atom = np.vstack([initializer.get_atom_fea(site.specie.number) for site in s])
    indices, distances = [], []
    padded_sites = 0
    for neighbors in s.get_all_neighbors(8, include_index=True):
        if neighbor_policy == "legacy":
            neighbors = sorted(neighbors, key=lambda x: x[1])
        elif neighbor_policy == "stable-v1":
            from .neighbors import stable_neighbors
            neighbors = stable_neighbors(neighbors)
        else:
            raise ValueError("Unknown neighbor ordering policy")
        if len(neighbors) < 12:
            padded_sites += 1
        indices.append([x[2] for x in neighbors[:12]] + [0] * max(0, 12 - len(neighbors)))
        distances.append([x[1] for x in neighbors[:12]] + [9.] * max(0, 12 - len(neighbors)))
    graph = ((torch.Tensor(atom), torch.Tensor(distance.expand(np.array(distances))), torch.LongTensor(indices)),
             torch.Tensor([0]), name)
    features, feature_names = pooled_features(graph, atom_density=len(s) / s.volume, mass_density=float(s.density))
    return graph, features, feature_names, padded_sites


def pooled_features(graph, atom_density, mass_density):
    atoms, bonds, _ = graph[0]
    arrays = [atoms.numpy().mean(axis=0), atoms.numpy().std(axis=0),
              bonds.numpy().mean(axis=(0, 1)), bonds.numpy().std(axis=(0, 1))]
    prefixes = ["atom_mean", "atom_std", "distance_mean", "distance_std"]
    names = [f"{prefix}_{i}" for prefix, array in zip(prefixes, arrays) for i in range(len(array))]
    values = np.concatenate(arrays + [np.array([atom_density, mass_density])]).astype(float)
    names += ["atom_density", "mass_density"]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite pooled graph descriptor")
    return values.tolist(), names


def feature_schema_hash(names):
    return hashlib.sha256(json.dumps({"version": FEATURE_VERSION, "features": names}, sort_keys=True).encode()).hexdigest()
