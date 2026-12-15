"""Compare generated descriptors with the authors' published descriptors."""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    names = json.loads((args.runtime / "feature_names.json").read_text())
    train = pd.read_csv(args.runtime / "model/thermal/ANN/train.csv")
    scales = train[names].std(ddof=0)
    frames = [pd.read_csv(args.data / "models/thermal" / (part + ".csv"))
              .rename(columns={"rho": "cell_v"}).assign(partition=part) for part in ["train", "val", "test"]]
    reference = pd.concat(frames).set_index("CoRE_name")
    geometry = {"Df", "Di", "Dif", "GPOAV", "GPONAV", "GPOV", "GSA", "POAV", "POAV_vol_frac",
                "PONAV", "PONAV_vol_frac", "VPOV", "VSA", "cell_v"}
    rac = [name for name in names if name not in geometry]
    results = []
    for result in json.loads(args.predictions.read_text()):
        if result["status"] != "success":
            raise RuntimeError("Reference structure failed: " + result["name"])
        actual = pd.Series(result["features"])
        expected = reference.loc[result["name"], names].astype(float)
        delta = (actual - expected).abs()
        standardized = delta / scales
        results.append({"id": result["name"], "cif_sha256": result["cif_sha256"],
                        "partition": reference.loc[result["name"], "partition"],
                        "rac_max_absolute_difference": float(delta[rac].max()),
                        "rac_max_standardized_difference": float(standardized[rac].max()),
                        "geometry_max_standardized_difference": float(standardized[list(geometry)].max()),
                        "largest_differences": standardized.nlargest(8).to_dict()})
    report = {"results": results,
              "caveat": "Three structures only. Geometric descriptors vary with Zeo++ version/Monte Carlo; this is not a global equivalence proof."}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
