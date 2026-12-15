"""Check a fixed small sample of ARC name-overlap clues against original raw geometries."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import warnings
import zipfile

from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_arc_exposure import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["arc", "qmof", "qmof-metadata", "name-audit", "v1-data", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(args.arc) != "f34705f426dbfc94d3c901af6c5064b8948b08f4cf3d122b778c96c601e92cfb" or sha(args.qmof) != "97d23c0b4f9e5a30888e53dc16222b90443ad7167c3284d2258615d9f44eceef":
        raise ValueError("Source archive changed")
    if sha(args.qmof_metadata) != "fc9facd7d0f5790d9df6418d283df8c07d2a5a0525b712426b644c6fb548b56b":
        raise ValueError("QMOF metadata changed")
    if sha(args.v1_data / "manifest.json") != "d3eeadff178e8a25eeafd1b94bde9a5e479bd1118f9f9740291be8e6e038b51c":
        raise ValueError("V1 exposure changed")
    candidates = json.loads((args.name_audit / "results.json").read_text())
    qmof = {row["qmof_id"]: row for row in json.loads(args.qmof_metadata.read_text())}
    v1 = {row["id"]: row for row in json.loads((args.v1_data / "manifest.json").read_text())["records"]}
    chosen = []
    for prefix in ["DB1", "DB12", "DB14"]:
        pool = [row for row in candidates if row["prefix"] == prefix and any(cid in qmof or cid in v1 for cid in row["matching_prior_ids"])]
        chosen.extend(sorted(pool, key=lambda row: hashlib.sha256(row["member"].encode()).hexdigest())[:6])
    settings = dict(ltol=.01, stol=.02, angle_tol=1, primitive_cell=True, scale=False, attempt_supercell=False, allow_subset=False)
    matcher = StructureMatcher(**settings, comparator=ElementComparator())
    args.output.mkdir(parents=True)
    paths = [args.arc, args.qmof, args.qmof_metadata, args.name_audit / "results.json", args.v1_data / "manifest.json", Path(__file__).resolve()]
    hashes = {str(path): sha(path) for path in paths}
    (args.output / "protocol.json").write_text(json.dumps({"scope": __doc__, "inputs_sha256": hashes,
        "selection": "Six lowest unseeded member-name SHA256 hints per DB1/DB12/DB14, no model scores",
        "members_before_comparison": [row["member"] for row in chosen], "matcher": settings, "comparator": "ElementComparator",
        "limits": "Selected name-hint sample only; match is tolerant geometry evidence, not proof of publication identity or absence of other duplicates"}, indent=2) + "\n")
    (args.output / "source.py").write_bytes(Path(__file__).read_bytes())
    with zipfile.ZipFile(args.qmof) as outer:
        raw_bytes = outer.read("qmof_database/unrelaxed_structures.zip")
    results = []
    with tarfile.open(args.arc, "r:gz") as arc, zipfile.ZipFile(io.BytesIO(raw_bytes)) as raw:
        raw_names = {Path(name).stem: name for name in raw.namelist() if name.endswith(".cif")}
        for row in chosen:
            available = [cid for cid in row["matching_prior_ids"] if cid in qmof or cid in v1]
            # Prefer the direct archived pre-DFT structure if available.
            cid = sorted(available, key=lambda cid: (cid not in qmof, cid))[0]
            record = dict(member=row["member"], prior_id=cid, status="failed")
            try:
                left = arc.extractfile(row["member"]).read()
                if cid in qmof:
                    right = raw.read(raw_names[qmof[cid]["name"]])
                    record["reference"] = "QMOF unrelaxed original archive member"
                else:
                    path = args.v1_data / "cifs" / (cid + ".cif")
                    if sha(path) != v1[cid]["cif_sha256"]:
                        raise ValueError("V1 CIF changed")
                    right = path.read_bytes()
                    record["reference"] = "Previously normalized original CoRE2019 input, no new relaxation"
                record.update(arc_payload_sha256=hashlib.sha256(left).hexdigest(), reference_payload_sha256=hashlib.sha256(right).hexdigest())
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    a, b = (Structure.from_str(payload.decode(), fmt="cif") for payload in [left, right])
                    rms = matcher.get_rms_dist(a, b)
                record.update(status="success", atoms=[len(a), len(b)], volume=[float(a.volume), float(b.volume)],
                              strict_tolerant_match=rms is not None, rms_normalized=list(map(float, rms)) if rms is not None else None,
                              parse_warnings=[str(w.message) for w in caught])
            except Exception as exc:
                record["error"] = type(exc).__name__ + ": " + str(exc)
            results.append(record)
    if any(sha(path) != value for path, value in hashes.items()):
        raise RuntimeError("Source changed during comparison")
    summary = {"scope": __doc__, "drawn_pairs": len(chosen), "compared": sum(r["status"] == "success" for r in results),
               "strict_tolerant_matches": sum(r.get("strict_tolerant_match", False) for r in results), "no_model_scores": True,
               "full_source_independence_proven": False}
    for name, value in [("results.json", results), ("summary.json", summary)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
