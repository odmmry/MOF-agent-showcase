"""Research-only distance classifier and fixed equal-weight fusion with V5."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path("reports/2026-12-15/distance")
ARCHIVE = Path("reports/2026-11-16")
NAMES = [f"distance_{stat}_{i}" for stat in ("mean", "std") for i in range(41)]


def read(path):
    return json.loads(path.read_text())


def features(role):
    data = read(Path(f"outputs/pu-provider-v5-{role}-run/cache/features.json"))
    indexes = [data["feature_names"].index(k) for k in NAMES]
    return {r["id"]: np.asarray(r["features"])[indexes] for r in data["records"] if r["status"] == "success"}


def fit(x):
    manifest = read(Path("outputs/pu-raw-provider-v5/development/manifest.json"))["records"]
    train = [r for r in manifest if r["split"] == "train" and r["id"] in x]
    if len(train) != 4157:
        raise ValueError("Unexpected train size")
    model = CatBoostClassifier(iterations=400, depth=6, learning_rate=.06, random_seed=42,
                               thread_count=4, auto_class_weights="Balanced", verbose=False,
                               allow_writing_files=False)
    model.fit(np.stack([x[r["id"]] for r in train]), [r["observed_label"] for r in train])
    return model


def predict(model, x, rows):
    scores = model.predict_proba(np.stack([x[r["id"]] for r in rows]))[:, 1]
    result = []
    for row, d in zip(rows, scores):
        v = row["v5"]
        result.append(dict(row, distance=float(d), fusion=float((v+d)/2)))
    return result


def history(model, role, x):
    path = ("provider-v5-development-fit/validation_predictions.json" if role == "development"
            else "provider-v5-holdout/predictions.json")
    rows = [dict(id=r["id"], source_provider=r["source_provider"], observed_label=r["observed_label"],
                 old=r["scores"]["original_CLscore"], v5=r["scores"]["catboost_graph_plus_legacy"])
            for r in read(ARCHIVE / path)]
    return predict(model, x, rows)


def summary(rows):
    y = [r["observed_label"] for r in rows]
    labels = ["P" if r["observed_label"] else r["source_provider"] for r in rows]
    def counts(mask):
        return {k: sum(int(b) for a,b in zip(labels,mask) if a == k) for k in sorted(set(labels))}
    out = {"total": counts([True]*len(rows))}
    for key in ("old", "v5", "distance", "fusion"):
        s = np.array([r[key] for r in rows])
        out[key] = dict(auc=roc_auc_score(y,s), selected=counts(s >= .75))
    return out


def plan():
    from scripts.replay_v5_external_sources import ARC, make_plan
    base = make_plan()
    past = [r for role in ("development", "holdout")
            for r in read(Path(f"outputs/pu-raw-provider-v5/{role}/manifest.json"))["records"]]
    seen = {r.get("chemical_group") for r in past} | {r["group_id"] for r in base["rows"]}
    hashes = {r.get("cif_sha256") for r in past} | {r["sha256"] for r in base["rows"]}
    ids = {r["id"] for r in past + base["rows"]}
    flags = ("prior_PU_name_or_family_hint", "whole_QMOF_name_or_family_hint", "exact_prior_source_payload",
             "exact_prior_normalized_CIF", "coarse_chemistry_seen_before", "exact_within_archive_predecessor")
    rows = [r for r in base["rows"] if r["observed_label"]]
    for r in sorted(read(ARC / "records.json"), key=lambda a: a["id"]):
        if r["prefix"] not in ("DB0", "DB5") or r["status"] != "success" or any(r[k] for k in flags):
            continue
        if r["chemical_group"] in seen or r["cif_sha256"] in hashes or r["id"] in ids:
            continue
        seen.add(r["chemical_group"])
        hashes.add(r["cif_sha256"])
        rows.append(dict(id=r["id"], observed_label=0, source_provider="ARC-"+r["prefix"],
                         group_id=r["chemical_group"], sha256=r["cif_sha256"],
                         cif=str(ARC/"cifs"/(r["id"]+".cif"))))
    base.update(rows=rows, scope="Reused COD positives; additional ARC identities only",
                primary_comparison="Distance vs V5 at >=0.75: retain at least as many P and no more U per source, one strict gain. Fusion exploratory.",
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    return base


def external_features(rows):
    from tempfile import TemporaryDirectory
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from mof_agent.pu_features import graph_from_cif
    from scripts.replay_v5_external_sources import RUNTIME
    x = {}
    with TemporaryDirectory() as tmp:
        for row in rows:
            s = Structure.from_file(row["cif"])
            normalized = Structure(s.lattice, s.species, s.frac_coords, to_unit_cell=True).get_sorted_structure()
            path = Path(tmp)/"input.cif"
            path.write_text(str(CifWriter(normalized, symprec=None)))
            if sha256(path.read_bytes()).hexdigest() != row["normalized_sha256"]:
                raise ValueError("CIF mismatch")
            _, values, names, _ = graph_from_cif(path, RUNTIME, row["id"], neighbor_policy="stable-v1")
            x[row["id"]] = [values[list(names).index(k)] for k in NAMES]
    return x


def save(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    from scripts.replay_v5_external_sources import score
    frozen = plan()
    if (ROOT/"plan.json").exists() and frozen != read(ROOT/"plan.json"):
        raise ValueError("Plan changed")
    save("plan.json", frozen)
    x = features("development")
    model = fit(x)
    groups = {"development": history(model, "development", x),
              "historical": history(model, "holdout", features("holdout"))}
    for key, rows in groups.items():
        print(key, summary(rows), flush=True)
    fresh = score(frozen)["rows"]
    save("reference.json", fresh)
    for key, rows in [("pilot", read(Path("reports/2026-12-07/outside-cohort-pilot/results.json"))["rows"]),
                      ("additional", fresh)]:
        valid = [r for r in rows if r["status"] == "scored"]
        groups[key] = predict(model, external_features(valid), valid)
        print(key, summary(groups[key]), flush=True)
    save("scores.json", groups)
    save("summary.json", {k: summary(v) for k,v in groups.items()})
