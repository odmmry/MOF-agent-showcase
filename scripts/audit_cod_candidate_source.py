"""Audit a pinned COD discovery index and already downloaded original structures."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

from mof_agent.structure import inspect_cif
from scripts.prepare_pu_raw_multisource import normalize_doi

ROOT = Path(__file__).resolve().parents[1]
RELEASE_MD5 = "252c6f70a20054796a71ee65df34fa64"
QMOF_METADATA_SHA256 = "fc9facd7d0f5790d9df6418d283df8c07d2a5a0525b712426b644c6fb548b56b"


def read_source_index(metadata, qmof_metadata):
    frozen = ROOT / "reports/2026-11-16/provider-v5-data"
    frozen_hashes = json.loads((frozen / "data_freeze_before_cache.json").read_bytes())["manifests_sha256"]
    exposed, fingerprints = set(), {}
    population = None
    for role in ("population", "development", "holdout"):
        name = f"{role}-manifest.json.gz"
        raw = gzip.decompress((frozen / name).read_bytes())
        fingerprints[name] = hashlib.sha256(raw).hexdigest()
        if fingerprints[name] != frozen_hashes[role]:
            raise ValueError("V5 identity manifest digest differs from the frozen record")
        records = json.loads(raw)["records"]
        exposed.update(normalize_doi(row.get("doi")) for row in records)
        if role == "population":
            population = records
    raw = qmof_metadata.read_bytes()
    fingerprints["qmof_metadata"] = hashlib.sha256(raw).hexdigest()
    if fingerprints["qmof_metadata"] != QMOF_METADATA_SHA256:
        raise ValueError("QMOF metadata differs from the frozen reference")
    exposed.update(normalize_doi(row["info"].get("doi")) for row in json.loads(raw))
    exposed.discard(None)

    raw = metadata.read_bytes()
    if hashlib.md5(raw).hexdigest() != RELEASE_MD5:
        raise ValueError("DREAMS COD index differs from the published release checksum")
    fingerprints["dreams_cod_index"] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw), population, exposed, fingerprints


def audit_metadata(metadata, qmof_metadata):
    source, _, exposed, fingerprints = read_source_index(metadata, qmof_metadata)
    accessions = {}
    for row in source["records"]:
        accession, paper = str(row["cod_id"]), row["paper"]
        if re.fullmatch(r"\d{7}", accession) is None:
            raise ValueError("Unexpected COD accession")
        source_paper = (paper["year"], normalize_doi(paper.get("doi")), paper.get("is_retracted"))
        if accessions.setdefault(accession, source_paper) != source_paper:
            raise ValueError("A COD accession has conflicting source paper metadata")
    if len(accessions) != source["meta"]["n_structures"] or len(source["records"]) != source["meta"]["n_records"]:
        raise ValueError("Published structure or variant count differs from source records")

    eligible = defaultdict(list)
    for accession, (year, doi, retracted) in accessions.items():
        if year in (2024, 2025, 2026) and doi and retracted is False:
            eligible[year].append(dict(cod_id=accession, doi=doi, year=year, doi_in_exposure=doi in exposed))
    by_year, samples = {}, []
    for year, rows in sorted(eligible.items()):
        unmatched = [row for row in rows if not row["doi_in_exposure"]]
        by_year[year] = dict(with_doi_and_no_retraction_flag=len(rows), unmatched_doi_accessions=len(unmatched),
                             distinct_unmatched_dois=len({row["doi"] for row in unmatched}))
        if year >= 2025:
            seen = set()
            for row in sorted(unmatched, key=lambda v: hashlib.sha256(
                    ("mof-agent-cod-intake-v1/" + v["cod_id"]).encode()).digest()):
                if row["doi"] not in seen:
                    samples.append(row)
                    seen.add(row["doi"])
                if len(seen) == 4:
                    break
    return dict(scope=__doc__, observed_model_results_used=False, independent_split_established=False,
                input_sha256=fingerprints, n_variants=len(source["records"]), n_cod_accessions=len(accessions),
                known_exposure_doi_count=len(exposed), by_year=by_year, spot_check_sample=samples)


def check_originals(samples, directory, include_publication=False):
    from pymatgen.io.cif import CifFile

    results = []
    for row in samples:
        path = directory / (row["cod_id"] + ".cif")
        if not path.is_file():
            results.append(dict(row, status="missing"))
            continue
        try:
            if path.stat().st_size > 25 * 1024 * 1024:
                results.append(dict(row, status="input_exceeds_25_MiB"))
                continue
            raw = path.read_bytes()
        except OSError as exc:
            results.append(dict(row, status="read_failed", error_type=type(exc).__name__))
            continue
        fingerprint = hashlib.sha256(raw).hexdigest()
        if include_publication:
            revision = re.search(rb"(?m)^#\$Revision: (\d+) \$", raw[:4096])
            row = dict(row, cod_revision=int(revision[1]) if revision else None)
        try:
            cif = CifFile.from_str(raw.decode("utf-8", errors="replace"))
            block = cif.data.get(row["cod_id"])
        except (ValueError, AssertionError, IndexError, ZeroDivisionError) as exc:
            results.append(dict(row, status="cif_metadata_parse_failed", sha256=fingerprint,
                                bytes=len(raw), error_type=type(exc).__name__))
            continue
        if block is None:
            results.append(dict(row, status="accession_mismatch", sha256=fingerprint))
            continue
        doi = normalize_doi(block.data.get("_journal_paper_doi"))
        if include_publication:
            fields = {"title": "_publ_section_title", "formula": "_chemical_formula_sum",
                      "moieties": "_chemical_formula_moiety", "journal_year": "_journal_year"}
            publication = {k: " ".join(str(block.data.get(v, "")).split()) or None for k, v in fields.items()}
            structures = [name for name, item in cif.data.items() if any(key.lower() in {
                "_atom_site_fract_x", "_atom_site_cartn_x", "_atom_site.fract_x", "_atom_site.cartn_x"
            } for key in item.data)]
            row = dict(row, publication=publication, structural_blocks=structures)
            if structures != [row["cod_id"]]:
                results.append(dict(row, status="unexpected_structure_blocks", sha256=fingerprint,
                                    bytes=len(raw), original_doi=doi, doi_matches=(doi == row["doi"])))
                continue
        structure = inspect_cif(path)
        flags = {k: structure[k] for k in ("status", "ordered", "metals", "has_carbon",
                                          "has_atomic_overlap", "overlap_check") if k in structure}
        eligible = (flags.get("status") == "success" and flags.get("ordered") and flags.get("metals")
                    and flags.get("has_carbon") and not flags.get("has_atomic_overlap"))
        results.append(dict(row, status="read", bytes=len(raw), sha256=fingerprint,
                            original_doi=doi, doi_matches=(doi == row["doi"]), structure=flags,
                            basic_eligible=bool(eligible)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--qmof-metadata", type=Path, required=True)
    parser.add_argument("--originals", type=Path, help="Locally saved COD accession CIFs")
    args = parser.parse_args()
    result = audit_metadata(args.metadata, args.qmof_metadata)
    if args.originals is not None:
        result["original_checks"] = check_originals(result["spot_check_sample"], args.originals)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
