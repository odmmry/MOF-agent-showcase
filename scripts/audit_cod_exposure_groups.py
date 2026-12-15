"""Group published COD processing variants and check frozen exposure identities."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import warnings
import zipfile

import networkx as nx
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.io.cif import CifWriter

from scripts.audit_arc_structures import chemistry
from scripts.audit_cod_candidate_source import read_source_index
from scripts.audit_reported_input_recovery import MATCHER
from scripts.prepare_pu_raw_multisource import digest, normalize_doi


ARCHIVE_MD5 = "4ce406c9ff2dc838eac8174317304683"
STRICT_MATCHER = dict(MATCHER, ltol=.01, stol=.02, angle_tol=1, scale=False)


def candidate_variants(source, exposed):
    selected = []
    for row in source["records"]:
        paper = row["paper"]
        doi = normalize_doi(paper.get("doi"))
        if paper["year"] not in (2025, 2026) or not doi or doi in exposed or paper.get("is_retracted") is not False:
            continue
        accession, variant = str(row["cod_id"]), row["variant"]
        expected = f"COD-{accession}_{'ION_' if row['ionic'] else ''}{variant}"
        if not accession.isdecimal() or len(accession) != 7 or variant not in {"FSR", "ASR"} or row["name"] != expected:
            raise ValueError("COD release variant naming differs from the declared identity")
        selected.append(dict(cod_id=accession, doi=doi, year=paper["year"], variant=variant, ionic=row["ionic"],
                             member=f"dreams-cod-cifs/{expected}_pacman.cif"))
    if len({row["member"] for row in selected}) != len(selected):
        raise ValueError("Duplicate COD release member")
    return sorted(selected, key=lambda row: (row["cod_id"], row["member"]))


def exposure_indexes(records):
    names = ("bytes", "normalized_cif", "nonmetal_composition", "full_composition")
    indexes = {name: defaultdict(list) for name in names}
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate frozen exposure identity")
    for row in records:
        for value in {row.get(key) for key in ("input_payload_sha256", "source_payload_sha256",
                                               "predecessor_cif_sha256", "cif_sha256")} - {None, ""}:
            indexes["bytes"][value].append(row["id"])
        for name, key in zip(names[1:], ("cif_sha256", "chemical_group", "composition")):
            if row.get(key):
                indexes[name][row[key]].append(row["id"])
    return indexes, by_id


def normalize_variant(data):
    raw_sha = sha256(data).hexdigest()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = Structure.from_str(data.decode(), fmt="cif")
            if not 1 <= len(parsed) <= 2000 or not math.isfinite(parsed.volume) or parsed.volume <= 0:
                return {"payload_sha256": raw_sha, "status": "unsupported_cell"}
            if not parsed.is_ordered:
                return {"payload_sha256": raw_sha, "status": "disordered"}
            if "C" not in parsed.composition or not any(e.is_metal for e in parsed.composition.elements):
                return {"payload_sha256": raw_sha, "status": "missing_metal_or_carbon"}
            structure = Structure(parsed.lattice, parsed.species, parsed.frac_coords,
                                  to_unit_cell=True).get_sorted_structure()
            normalized = str(CifWriter(structure, symprec=None)).encode()
        except (ValueError, OSError, IndexError, KeyError) as exc:
            return {"payload_sha256": raw_sha, "status": "parse_failed", "error_type": type(exc).__name__}
    return {"payload_sha256": raw_sha, "status": "normalized", "sites": len(structure),
            "normalized_sha256": sha256(normalized).hexdigest(),
            "nonmetal_composition": chemistry(structure.composition),
            "full_composition": structure.composition.reduced_formula}


def group_accessions(variants, frozen_records):
    graph = nx.Graph()
    for row in variants:
        key = ("COD", row["cod_id"])
        graph.add_edge(key, ("DOI", row["doi"]))
        for field in ("payload_sha256", "normalized_sha256", "nonmetal_composition"):
            if row.get(field):
                graph.add_edge(key, (field, row[field]))
        for field in ("bytes", "normalized_cif", "nonmetal_composition", "full_composition"):
            for historical_id in row["matches"][field]:
                graph.add_edge(key, ("historical_group", frozen_records[historical_id]["group_id"]))

    groups = []
    for component in nx.connected_components(graph):
        ids = sorted(value for kind, value in component if kind == "COD")
        history = sorted(value for kind, value in component if kind == "historical_group")
        groups.append(dict(cod_ids=ids, DOIs=sorted(value for kind, value in component if kind == "DOI"),
                           exposure_groups=history))
    return sorted(groups, key=lambda group: group["cod_ids"][0])


def compare_geometry(variants, historical_records, archive, history_directory):
    strict, tolerant = (StructureMatcher(**policy, comparator=ElementComparator())
                        for policy in (STRICT_MATCHER, MATCHER))
    by_formula = defaultdict(list)
    for row in variants:
        if row["status"] == "normalized":
            by_formula[row["full_composition"]].append(row)

    @lru_cache(maxsize=256)
    def variant_structure(member):
        data = archive.read(member)
        return Structure.from_str(data.decode(), fmt="cif")

    @lru_cache(maxsize=256)
    def historical_structure(identity):
        row = historical_records[identity]
        directory = "holdout/cifs" if row["partition_role"] == "holdout" else "prepared-development-cifs"
        raw = (history_directory / directory / (identity + ".cif")).read_bytes()
        if sha256(raw).hexdigest() != row["cif_sha256"]:
            raise RuntimeError(f"Historical geometry differs from frozen identity: {identity}")
        return Structure.from_str(raw.decode(), fmt="cif")

    def match(first, second, **identity):
        try:
            left, right = first(), second()
            first_rms = strict.get_rms_dist(left, right)
            second_rms = tolerant.get_rms_dist(left, right)
            return dict(identity, status="success",
                        strict_rms=list(map(float, first_rms)) if first_rms is not None else None,
                        tolerant_rms=list(map(float, second_rms)) if second_rms is not None else None)
        except (ValueError, OSError, IndexError, KeyError) as exc:
            return dict(identity, status="failed", error_type=type(exc).__name__)

    historical, within_cod = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rows in by_formula.values():
            for row in rows:
                for identity in row["matches"]["full_composition"]:
                    historical.append(match(lambda: variant_structure(row["member"]), lambda: historical_structure(identity),
                                            member=row["member"], reference_id=identity,
                                            reference_sha256=historical_records[identity]["cif_sha256"]))
            for left, right in combinations(rows, 2):
                if left["cod_id"] != right["cod_id"]:
                    within_cod.append(match(lambda: variant_structure(left["member"]), lambda: variant_structure(right["member"]),
                                            member=left["member"], other_member=right["member"]))
    return {"strict_matcher": STRICT_MATCHER, "tolerant_matcher": MATCHER,
            "comparator": "ElementComparator", "historical": historical, "within_cod": within_cod}


def audit(metadata, qmof, archive, history_directory=None):
    source, historical, exposed, fingerprints = read_source_index(metadata, qmof)
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("COD structures archive differs from the published MD5")
    fingerprints["dreams_cod_archive"] = digest(archive)
    variants = candidate_variants(source, exposed)
    indexes, historical_by_id = exposure_indexes(historical)
    with zipfile.ZipFile(archive) as packaged:
        counts = Counter(entry.filename for entry in packaged.infolist() if not entry.is_dir())
        for row in variants:
            member = row["member"]
            if counts[member] > 1:
                raise ValueError(f"Duplicate archive entry: {member}")
            if not counts[member]:
                row["status"] = "missing_variant"
            elif packaged.getinfo(member).file_size > 25 * 1024 * 1024:
                row["status"] = "input_exceeds_25_MiB"
            else:
                row.update(normalize_variant(packaged.read(member)))
            row["matches"] = {name: sorted(indexes[name].get(row.get(key), []))
                              for name, key in zip(indexes, ("payload_sha256", "normalized_sha256",
                                                             "nonmetal_composition", "full_composition"))}
        geometry = compare_geometry(variants, historical_by_id, packaged, history_directory) if history_directory else None
    groups = group_accessions(variants, historical_by_id)
    return {"scope": __doc__, "input_sha256": fingerprints, "observed_labels_assigned": False,
            "model_scores_computed": False, "independent_split_established": False,
            "frozen_exposure_identities": len(historical), "variants": variants, "groups": groups,
            "same_composition_geometry": geometry}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "qmof-metadata", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--history-directory", type=Path, help="Run geometry matching with the frozen prepared V5 CIFs")
    args = parser.parse_args()
    print(json.dumps(audit(args.metadata, args.qmof_metadata, args.archive, args.history_directory),
                     indent=2, allow_nan=False))
