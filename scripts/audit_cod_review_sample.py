"""Freeze a COD review sample by connected group and verify its original CIFs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from scripts.audit_cod_candidate_source import check_originals
from scripts.audit_framework_connectivity import audit_cif


SEED = "mof-agent-cod-original-review-20261121-v1"
PER_YEAR = 6


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def review_groups(audit):
    by_accession = {}
    for row in audit["variants"]:
        facts = {"cod_id": row["cod_id"], "doi": row["doi"], "year": row["year"]}
        if by_accession.setdefault(row["cod_id"], facts) != facts:
            raise ValueError("Conflicting publication metadata across COD variants")
    groups = audit["groups"]
    codes = [code for group in groups for code in group["cod_ids"]]
    if sorted(codes) != sorted(by_accession):
        raise ValueError("Group membership differs from the complete shortlist")
    unlinked = [sorted(group["cod_ids"]) for group in groups if not group["exposure_groups"]]
    return by_accession, unlinked


def review_row(facts, group):
    return dict(facts, connected_group_sha256=digest("\n".join(group)),
                url=f"https://cod.psdi.ac.uk/{facts['cod_id']}.cif")


def select(audit, previous):
    by_accession, groups = review_groups(audit)
    prospective = [group for group in groups if previous.isdisjoint(group)]
    frozen, used = [], set()
    for year in (2025, 2026):
        ranked = sorted(prospective, key=lambda group: digest(f"{SEED}/{year}/" + ",".join(group)))
        count = 0
        for group in ranked:
            key = digest("\n".join(group))
            eligible = [code for code in group if by_accession[code]["year"] == year]
            if not eligible or key in used:
                continue
            code = min(eligible, key=lambda candidate: digest(f"{SEED}/accession/{candidate}"))
            frozen.append(review_row(by_accession[code], group))
            used.add(key)
            count += 1
            if count == PER_YEAR:
                break
        if count != PER_YEAR:
            raise ValueError(f"Only {count} distinct eligible review groups for {year}")
    if len({r["doi"] for r in frozen}) != len(frozen):
        raise ValueError("Review sample repeats a publication")
    return frozen


def build_plan(audit_path, audit_summary, previous_path=None):
    payload = gzip.decompress(audit_path.read_bytes())
    audit_sha = hashlib.sha256(payload).hexdigest()
    if audit_sha != json.loads(audit_summary.read_bytes())["audit_sha256_uncompressed"]:
        raise ValueError("Review sample source differs from the committed exposure audit")
    audit = json.loads(payload)
    if previous_path is None:
        by_accession, groups = review_groups(audit)
        rows = [review_row(by_accession[code], group) for group in groups for code in group]
        return {"scope": "Check original CIFs across the full shortlist without detected historical links",
                "selection": "Every accession in groups without a detected exposure link, including earlier samples",
                "exposure_audit_sha256": audit_sha, "sample": sorted(rows, key=lambda row: row["cod_id"])}
    previous_payload = previous_path.read_bytes()
    previous = {row["cod_id"] for row in json.loads(previous_payload)["spot_check_sample"]}
    return {"scope": __doc__, "seed": SEED, "per_year": PER_YEAR,
            "selection": "Hash-ranked connected groups with no detected frozen exposure; one accession per group; "
                         "exclude every group containing a previously inspected accession; no replacement",
            "exposure_audit_sha256": audit_sha,
            "previous_review_sha256": hashlib.sha256(previous_payload).hexdigest(),
            "sample": select(audit, previous)}


def review(plan, originals, historical=None):
    if historical is not None:
        from scripts.audit_cod_exposure_groups import exposure_indexes, normalize_variant

        indexes, _ = exposure_indexes(historical)
    checked = check_originals(plan["sample"], originals, include_publication=historical is not None)
    for row in checked:
        if (row["status"] == "read" and row["doi_matches"] and row["basic_eligible"]
                and row["structure"].get("overlap_check") == "completed"):
            path = originals / (row["cod_id"] + ".cif")
            graph = audit_cif(path)
            if graph.get("cif_sha256") != row["sha256"]:
                raise ValueError("Original CIF changed during the audit")
            row["connectivity"] = graph
            if historical is not None:
                normalized = normalize_variant(path.read_bytes())
                if normalized["payload_sha256"] != row["sha256"]:
                    raise ValueError("Original CIF changed during the historical comparison")
                fields = {"bytes": "payload_sha256", "normalized_cif": "normalized_sha256",
                          "nonmetal_composition": "nonmetal_composition", "full_composition": "full_composition"}
                row["original_exposure"] = {"normalized": normalized, "matches": {
                    name: sorted(indexes[name].get(normalized.get(key), [])) for name, key in fields.items()}}
    return {"plan": plan, "results": checked, "supervised_labels_assigned": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exposure-audit", "exposure-summary"):
        parser.add_argument("--" + name, type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--previous-review", type=Path, help="Exclude earlier samples, then draw one accession per group")
    scope.add_argument("--whole-shortlist", action="store_true", help="Include all accessions without detected historical links")
    parser.add_argument("--originals", type=Path)
    args = parser.parse_args()
    plan = build_plan(args.exposure_audit, args.exposure_summary, args.previous_review)
    report = plan
    if args.originals is not None:
        historical = None
        if args.whole_shortlist:
            from scripts.audit_cod_candidate_source import ROOT
            name = "population-manifest.json.gz"
            frozen = gzip.decompress((ROOT / "reports/2026-11-16/provider-v5-data" / name).read_bytes())
            expected = json.loads(args.exposure_summary.read_bytes())["input_sha256"][name]
            if hashlib.sha256(frozen).hexdigest() != expected:
                raise ValueError("Historical geometry manifest differs from the frozen exposure audit")
            historical = json.loads(frozen)["records"]
        report = review(plan, args.originals, historical)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
