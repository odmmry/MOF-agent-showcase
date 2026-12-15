"""Find public COD counterparts for missing V5 QMOF validation inputs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import warnings
import zipfile

from scripts.audit_cod_candidate_source import check_originals, read_source_index
from scripts.prepare_pu_raw_multisource import digest, normalize_doi


COD_ARCHIVE_MD5 = "4ce406c9ff2dc838eac8174317304683"
RELAXED_ARCHIVE_MD5 = "e142d4fe49cce5797d9c62bbad3c0d54"
SIZE_LIMIT = 25 * 1024 * 1024


def make_plan(cod_index, qmof_metadata):
    source, historical, _, inputs = read_source_index(cod_index, qmof_metadata)
    targets = [r for r in historical if r["partition_role"] == "development" and r["split"] == "validation"
               and r["observed_label"] == 1 and r["status"] == "failed" and r["source_provider"] == "CSD"]
    metadata = {r["qmof_id"]: r for r in json.loads(qmof_metadata.read_bytes())}
    papers = defaultdict(list)
    for entry in source["records"]:
        paper = entry["paper"]
        doi = normalize_doi(paper.get("doi"))
        if not doi or paper.get("is_retracted") is not False:
            continue
        cod_id = str(entry["cod_id"])
        variant = entry["variant"]
        expected = f"COD-{cod_id}_{'ION_' if entry['ionic'] else ''}{variant}"
        if not re.fullmatch(r"[0-9]{7}", cod_id) or variant not in {"FSR", "ASR"} or entry["name"] != expected:
            raise ValueError("Unexpected published COD variant identity")
        papers[doi].append(dict(cod_id=cod_id, ionic=entry["ionic"], variant=variant,
                                member=f"dreams-cod-cifs/{expected}_pacman.cif"))
    rows = []
    for target in sorted(targets, key=lambda row: row["id"]):
        cid = target["id"]
        info = metadata[cid]["info"]
        doi = normalize_doi(info["doi"])
        if doi != normalize_doi(target["doi"]):
            raise ValueError("Historical target DOI mismatch: " + cid)
        variants = sorted(papers.get(doi, []), key=lambda row: row["member"])
        rows.append(dict(id=cid, source_id=target["source_id"], group_id=target["group_id"], doi=doi,
                         relaxed_member=f"relaxed_structures/{cid}.cif", variants=variants))
    return {"scope": "Existing missing QMOF validation identities, pinned public COD release and original DOI",
            "policy": "Compare FSR and ION_FSR only. Require equal reduced full composition and the prior "
                      "element-aware geometry policy. Multiple accessions or target collisions remain ambiguous.",
            "inputs_sha256": inputs, "targets": rows}


def open_structure(payload):
    from pymatgen.core import Structure

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = Structure.from_str(payload.decode(), fmt="cif")
    if (not structure.is_ordered or not 1 <= len(structure) <= 2000
            or not math.isfinite(structure.volume) or structure.volume <= 0):
        raise ValueError("Unsupported disorder, site count or cell volume")
    return structure


def comparison(plan, cod_archive, relaxed_archive):
    from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
    from scripts.audit_reported_input_recovery import MATCHER

    if digest(cod_archive, "md5") != COD_ARCHIVE_MD5 or digest(relaxed_archive, "md5") != RELAXED_ARCHIVE_MD5:
        raise ValueError("COD or QMOF archive differs from the pinned release")
    matcher = StructureMatcher(**MATCHER, comparator=ElementComparator())
    rows = []
    with zipfile.ZipFile(cod_archive) as cod, zipfile.ZipFile(relaxed_archive) as reference:
        member_counts = Counter(cod.namelist())
        reference_counts = Counter(reference.namelist())

        @lru_cache(maxsize=64)
        def load_cod(member):
            if member_counts[member] != 1 or cod.getinfo(member).file_size > SIZE_LIMIT:
                raise ValueError("Missing, ambiguous or oversized COD archive member")
            raw = cod.read(member)
            return open_structure(raw), hashlib.sha256(raw).hexdigest()

        for target in plan["targets"]:
            row = dict(id=target["id"], source_id=target["source_id"], group_id=target["group_id"],
                       doi=target["doi"], attempts=[])
            rows.append(row)
            variants = [variant for variant in target["variants"] if variant["variant"] == "FSR"]
            if not variants:
                row["status"] = "no_doi" if not row["doi"] else "no_fsr" if target["variants"] else "doi_absent"
                continue
            member = target["relaxed_member"]
            try:
                if reference_counts[member] != 1 or reference.getinfo(member).file_size > SIZE_LIMIT:
                    raise ValueError("Missing, ambiguous or oversized QMOF geometry reference")
                raw = reference.read(member)
                row["relaxed_reference_sha256"] = hashlib.sha256(raw).hexdigest()
                optimized = open_structure(raw)
            except Exception as exc:
                row.update(status="reference_failed", error=f"{type(exc).__name__}: {exc}")
                continue
            formula = optimized.composition.reduced_formula
            row["reference_formula"] = formula
            for variant in variants:
                item = dict(variant, status="error")
                row["attempts"].append(item)
                try:
                    structure, item["sha256"] = load_cod(variant["member"])
                    item["formula"] = structure.composition.reduced_formula
                    if item["formula"] != formula:
                        item["status"] = "composition_differs"
                    elif matcher.fit(structure, optimized, symmetric=True):
                        rms = matcher.get_rms_dist(structure, optimized)
                        item.update(status="geometry_match", normalized_rms=[float(x) for x in rms])
                    else:
                        item["status"] = "geometry_differs"
                except Exception as exc:
                    item.update(status="error", error=f"{type(exc).__name__}: {exc}")
            matched_ids = sorted({item["cod_id"] for item in row["attempts"] if item["status"] == "geometry_match"})
            status = {0: "no_match", 1: "one_accession"}.get(len(matched_ids), "ambiguous_accessions")
            if status != "ambiguous_accessions" and any(item["status"] == "error" for item in row["attempts"]):
                status = "incomplete_comparison"
            row.update(cod_matches=matched_ids, status=status)

    targets_per_accession = Counter(code for row in rows for code in row.get("cod_matches", []))
    original_plan = []
    for row in rows:
        if row["status"] != "one_accession":
            continue
        code = row["cod_matches"][0]
        if targets_per_accession[code] != 1:
            row["status"] = "shared_accession"
        else:
            original_plan.append(dict(id=row["id"], cod_id=code, doi=row["doi"], reference_formula=row["reference_formula"],
                                      url=f"https://cod.psdi.ac.uk/{code}.cif"))
    return {"rows": rows, "scope": plan["scope"], "status_counts": dict(Counter(row["status"] for row in rows)),
            "original_plan": original_plan, "matcher": MATCHER, "symmetric_fit": True,
            "archive_sha256": {path.name: digest(path) for path in (cod_archive, relaxed_archive)},
            "validation_membership_changed": False, "scores_computed": False}


def inspect_originals(report, originals, cod_archive):
    from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
    from scripts.audit_cod_exposure_groups import STRICT_MATCHER

    if digest(cod_archive, "md5") != COD_ARCHIVE_MD5:
        raise ValueError("COD archive differs from the pinned release")
    comparison_by_id = {row["id"]: row for row in report["rows"]}
    matcher = StructureMatcher(**STRICT_MATCHER, comparator=ElementComparator())
    rows = check_originals(report["original_plan"], originals, include_publication=True)
    with zipfile.ZipFile(cod_archive) as archive:
        for row in rows:
            row["raw_counterpart"] = row["status"]
            if row["status"] != "read":
                continue
            if not row["doi_matches"] or not row["basic_eligible"] or row["structure"].get("overlap_check") != "completed":
                row["raw_counterpart"] = "doi_mismatch" if not row["doi_matches"] else "basic_rejected"
                continue
            path = originals / (row["cod_id"] + ".cif")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Downloaded COD input changed during verification")
            try:
                parsed = open_structure(raw)
                formula = parsed.composition.reduced_formula
                row["original_formula"] = formula
                if formula != row["reference_formula"]:
                    row["raw_counterpart"] = "composition_differs"
                    continue
                members = [item for item in comparison_by_id[row["id"]]["attempts"]
                           if item["status"] == "geometry_match" and item["cod_id"] == row["cod_id"]]
                strict_matches = []
                for item in members:
                    processed = archive.read(item["member"])
                    if hashlib.sha256(processed).hexdigest() != item["sha256"]:
                        raise ValueError("Published member differs from the pinned comparison")
                    if matcher.fit(parsed, open_structure(processed), symmetric=True):
                        strict_matches.append(item["member"])
                row.update(raw_counterpart="same_composition_strict_geometry" if strict_matches else "geometry_differs",
                           strict_variant_matches=strict_matches)
            except (ValueError, OSError, AssertionError, IndexError, KeyError, TypeError) as exc:
                row.update(raw_counterpart="comparison_failed", comparison_error=f"{type(exc).__name__}: {exc}")
    return rows


def audit_prepared(report, cod_archive, destination):
    from mof_agent.structure import basic_eligible, inspect_cif
    from scripts.audit_cod_candidate_source import ROOT
    from scripts.audit_cod_exposure_groups import normalize_variant
    from scripts.prepare_pu_raw_multisource import group_records

    history = ROOT / "reports/2026-11-16/provider-v5-data"
    payload = gzip.decompress((history / "population-manifest.json.gz").read_bytes())
    expected = json.loads((history / "data_freeze_before_cache.json").read_bytes())["manifests_sha256"]["population"]
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("V5 population differs from the frozen manifest")
    if digest(cod_archive, "md5") != COD_ARCHIVE_MD5:
        raise ValueError("COD archive differs from the pinned release")
    population = json.loads(payload)["records"]
    by_id = {row["id"]: row for row in population}
    geometry = {row["id"]: row for row in report["rows"]}
    previous = {row["id"] for row in json.loads((ROOT / "reports/2026-11-19/reported-input-recovery/results.json").read_bytes())
                if row["status"] == "candidate"}
    destination.mkdir(parents=True, exist_ok=False)
    rows = []
    with zipfile.ZipFile(cod_archive) as archive:
        for identity in report["original_plan"]:
            cid, code = identity["id"], identity["cod_id"]
            target = by_id[cid]
            row = dict(id=cid, cod_id=code, previous_core_candidate=cid in previous)
            rows.append(row)
            if (target["status"], target["partition_role"], target["split"]) != ("failed", "development", "validation"):
                raise ValueError("Recovery target is outside the frozen validation failures: " + cid)
            matches = [entry for entry in geometry[cid]["attempts"]
                       if entry["cod_id"] == code and entry["status"] == "geometry_match"]
            if len(matches) != 1:
                row["status"] = "ambiguous_variant"
                continue
            member = matches[0]
            raw = archive.read(member["member"])
            if hashlib.sha256(raw).hexdigest() != member["sha256"]:
                raise ValueError("COD published counterpart differs from the comparison receipt")
            path = destination / (code + ".cif")
            path.write_bytes(raw)
            normalized = normalize_variant(raw)
            row.update(member=member["member"], sha256=member["sha256"], normalized=normalized)
            structure = inspect_cif(path)
            if (not basic_eligible(structure) or structure.get("overlap_check") != "completed"
                    or normalized["status"] != "normalized"):
                row.update(status="basic_rejected", structure=structure)
                continue
            row.update(status="basic_pass", sites=structure["sites"], minimum_distance_A=structure["minimum_distinct_site_distance_A"])
            target.update(cif_sha256=normalized["normalized_sha256"], chemical_group=normalized["nonmetal_composition"])

    # Reuse the frozen study's grouping keys, then inspect the old assignment of each member.
    original_roles = {row["id"]: (row["partition_role"], row["split"]) for row in population}
    group_records(population, "cod-qmof-recovery-diagnostic")
    groups = defaultdict(set)
    for row in population:
        groups[row["group_id"]].add(original_roles[row["id"]])
    for row in rows:
        if row["status"] == "basic_pass":
            group = by_id[row["id"]]["group_id"]
            row.update(linked_frozen_partitions=sorted(groups[group]), diagnostic_group_sha256=group)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage, options in (("plan", ("cod-index", "qmof-metadata")),
                           ("compare", ("plan", "cod-archive", "relaxed-archive")),
                           ("originals", ("comparison", "directory", "cod-archive")),
                           ("prepared", ("comparison", "directory", "cod-archive"))):
        command = sub.add_parser(stage)
        for option in options:
            command.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "plan":
        result = make_plan(args.cod_index, args.qmof_metadata)
    elif args.stage == "compare":
        raw = args.plan.read_bytes()
        result = comparison(json.loads(raw), args.cod_archive, args.relaxed_archive)
        result["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    else:
        raw = args.comparison.read_bytes()
        previous = json.loads(raw)
        if args.stage == "originals":
            rows = inspect_originals(previous, args.directory, args.cod_archive)
            status_field = "raw_counterpart"
        else:
            rows = audit_prepared(previous, args.cod_archive, args.directory)
            status_field = "status"
        result = {"comparison_sha256": hashlib.sha256(raw).hexdigest(), "rows": rows,
                  "status_counts": dict(Counter(row[status_field] for row in rows))}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
