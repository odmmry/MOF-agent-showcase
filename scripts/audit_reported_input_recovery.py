"""Audit CoRE counterparts for missing V5 validation inputs without changing partitions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import tarfile
import warnings
import zipfile

from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Composition, Structure
from pymatgen.io.cif import CifWriter

from mof_agent.structure import inspect_cif
from scripts.prepare_pu_raw_multisource import group_records

EXPECTED = {
    "population": ("sha256", "b6a4344815daa32a2d484404153cbc88d5b077b44f5d8fa9a0beb25555151da4"),
    "asr": ("sha256", "9a15ac96a3c13deba532b0be2d1b9d528580578b6e33f516a8b824e1bf5e2340"),
    "fsr": ("md5", "2a374f67a756899f1607b7bea590e409"),
    "v2": ("md5", "f0af5f8cbeac0f3a622dac42b71f59bd"),
    "relaxed": ("md5", "e142d4fe49cce5797d9c62bbad3c0d54"),
}
MATCHER = dict(ltol=.15, stol=.2, angle_tol=5, primitive_cell=True, scale=True,
               attempt_supercell=False, allow_subset=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def named_variant(name):
    member = Path(name)
    if member.suffix.lower() != ".cif":
        return None
    stem = member.stem.upper()
    match = re.fullmatch(r"([A-Z]{6}\d{0,2})_(?:FREEONLY|FSR)", stem)
    if match:
        return match[1]
    if "fsr" in {part.lower() for part in member.parts[:-1]}:
        match = re.fullmatch(r"([A-Z]{6}\d{0,2})(?:_FREEONLY_PACMAN)?", stem)
        if match:
            return match[1]
    return None


def evaluate(payload, reference, destination, matcher):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        original = Structure.from_str(payload.decode(), fmt="cif")
        if not original.is_ordered or not 1 <= len(original) <= 2000 or original.volume <= 0:
            return {"status": "unsupported_structure"}
        normalized = Structure(original.lattice, original.species, original.frac_coords,
                               to_unit_cell=True).get_sorted_structure()
        destination.write_text(str(CifWriter(normalized, symprec=None)), encoding="utf-8")
        facts = inspect_cif(destination)
        if not (facts.get("status") == "success" and facts.get("has_carbon") and facts.get("metals")
                and facts.get("has_atomic_overlap") is False):
            return {"status": "basic_rejected", "structure": facts}
        if reference is None:
            return {"status": "basic_pass", "structure": facts}
        relaxed = Structure.from_str(reference.decode(), fmt="cif")
        same_composition = original.composition.reduced_formula == relaxed.composition.reduced_formula
        matches = same_composition and bool(matcher.fit(original, relaxed))
    amounts = {e.symbol: n for e, n in normalized.composition.element_composition.items()
               if not e.is_metal and e.symbol not in {"H", "F", "Cl", "Br", "I"}}
    return dict(status="counterpart" if matches else "geometry_or_composition_unconfirmed",
                composition_equal=same_composition, cif_sha256=sha(destination.read_bytes()),
                chemical_group=Composition(amounts).reduced_formula, structure=facts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("population", "asr", "fsr", "relaxed", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--v2", type=Path)
    args = parser.parse_args()
    inputs = {}
    for key, (algorithm, expected) in EXPECTED.items():
        path = getattr(args, key)
        if path is None:
            continue
        payload = path.read_bytes()
        if hashlib.new(algorithm, payload).hexdigest() != expected:
            raise ValueError(f"{key} differs from the fixed archive")
        inputs[key] = {"name": path.name, "sha256": sha(payload)}
    population = json.loads(args.population.read_text())["records"]
    target = [r for r in population if r["split"] == "validation" and r["observed_label"] == 1
              and r["status"] == "failed" and r["partition_role"] == "development"]
    if len(target) != 343:
        raise ValueError("Target population changed")
    args.output.mkdir(parents=True, exist_ok=False)
    candidates = args.output / "screened-cifs"
    candidates.mkdir()
    (args.output / "protocol.json").write_text(json.dumps(dict(
        inputs=inputs, source_sha256=sha(Path(__file__).read_bytes()), matcher=MATCHER,
        scope="Identity and geometry audit for prepared non-DFT counterparts, no model scores",
        policy="Exact full FSR refcode and explicit FSR variant. QMOF DFT used only as comparison. Original CoRE2019 ASR failures rechecked by exact member stem. Distinct matching CIFs remain ambiguous. V2 entries in NCR retain their source flag and cannot promote a counterpart."
    ), indent=2) + "\n")
    matcher = StructureMatcher(**MATCHER, comparator=ElementComparator())
    findings = []
    from contextlib import ExitStack

    with ExitStack() as stack:
        fsr = stack.enter_context(tarfile.open(args.fsr))
        asr = stack.enter_context(tarfile.open(args.asr))
        relaxed = stack.enter_context(zipfile.ZipFile(args.relaxed))
        by_fsr, by_asr = defaultdict(list), defaultdict(list)
        for archive, members, kind in [(fsr, fsr.getnames(), "fsr")]:
            for name in members:
                if key := named_variant(name):
                    by_fsr[key].append((kind, name, archive))
        if args.v2 is not None:
            v2 = stack.enter_context(zipfile.ZipFile(args.v2))
            for name in v2.namelist():
                if key := named_variant(name):
                    by_fsr[key].append(("v2", name, v2))
        for name in asr.getnames():
            if name.lower().endswith(".cif"):
                by_asr[Path(name).stem.upper()].append(("asr", name, asr))
        relaxed_members = set(relaxed.namelist())
        for target_row in target:
            cid, source = target_row["id"], target_row["source_id"]
            qmof = cid.startswith("qmof-")
            ref = re.fullmatch(r"([A-Z]{6}\d{0,2})_FSR", source.upper())
            members = by_fsr[ref[1]] if qmof and ref else by_asr[source.upper()] if not qmof else []
            record = dict(id=cid, source_id=source, attempts=[])
            reference_path = f"relaxed_structures/{cid}.cif"
            reference = relaxed.read(reference_path) if qmof and reference_path in relaxed_members else None
            for index, (kind, name, archive) in enumerate(members):
                item = dict(archive=kind, member=name, source_ncr=kind == "v2" and "NCR" in Path(name).parts)
                dst = candidates / f"{cid}-{index}.cif"
                try:
                    payload = archive.read(name) if isinstance(archive, zipfile.ZipFile) else archive.extractfile(name).read()
                    item["payload_sha256"] = sha(payload)
                    item.update(evaluate(payload, reference, dst, matcher))
                except Exception as exc:
                    item.update(status="parse_or_comparison_failed", error=f"{type(exc).__name__}: {exc}")
                record["attempts"].append(item)
            eligible = {a["cif_sha256"]: a for a in record["attempts"]
                        if a["status"] == "counterpart" and not a["source_ncr"]}
            record["status"] = ("candidate" if len(eligible) == 1 else "distinct_matches" if eligible
                                else "matches_failed_checks" if members else "no_exact_member")
            if len(eligible) == 1:
                fields = next(iter(eligible.values()))
                target_row.update(chemical_group=fields["chemical_group"], cif_sha256=fields["cif_sha256"])
            findings.append(record)
    old_splits = {r["id"]: r["split"] for r in population}
    group_records(population, "recovery-diagnostic")
    splits_by_group = defaultdict(set)
    for row in population:
        splits_by_group[row["group_id"]].add(old_splits[row["id"]])
    groups_by_id = {r["id"]: r["group_id"] for r in population}
    for row in findings:
        if row["status"] == "candidate":
            row["linked_frozen_splits"] = sorted(splits_by_group[groups_by_id[row["id"]]])
    for name, value in [("results.json", findings), ("summary.json", dict(
        targets=len(findings), outcomes=dict(Counter(r["status"] for r in findings)),
        candidate_links=dict(Counter(",".join(r["linked_frozen_splits"]) for r in findings if r["status"]=="candidate"))))]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
