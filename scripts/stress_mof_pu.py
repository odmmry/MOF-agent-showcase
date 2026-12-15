"""Apply fixed geometry perturbations to the evaluated P/U test set, without fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mof_agent.pu_features import graph_from_cif, feature_schema_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/pu_stress_v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    records = json.loads((args.benchmark / "test_predictions.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    output = {"protocol": protocol, "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
              "original_test_sha256": hashlib.sha256((args.benchmark / "test_predictions.json").read_bytes()).hexdigest(),
              "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "levels": []}
    for std in protocol["standard_deviations_A"]:
        level = {"std_A": std, "records": []}
        for index, record in enumerate(records):
            result = {"id": record["id"], "status": "failed"}
            try:
                original = args.data / "cifs" / (record["id"] + ".cif")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    s = Structure.from_file(original)
                seed = int(hashlib.sha256((str(protocol["seed"]) + ":" + record["id"]).encode()).hexdigest()[:16], 16)
                displacement = np.random.default_rng(seed).normal(0, std, size=(len(s), 3))
                perturbed = Structure(s.lattice, s.species, s.cart_coords + displacement, coords_are_cartesian=True, to_unit_cell=True)
                path = args.output / "perturbed-current.cif"
                CifWriter(perturbed, symprec=None).write_file(path)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _, values, names, _ = graph_from_cif(path, args.runtime, record["id"])
                result.update(status="success", features=values)
                output["feature_schema_sha256"] = feature_schema_hash(names)
            except Exception as exc:
                result["error"] = type(exc).__name__ + ": " + str(exc)
            level["records"].append(result)
            if (index + 1) % 100 == 0:
                print("Stress level", std, "candidates", index + 1, flush=True)
        output["levels"].append(level)
        (args.output / "features.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
