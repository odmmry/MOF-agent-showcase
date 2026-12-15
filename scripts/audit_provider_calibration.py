"""Test same-provider threshold calibration on saved V5 development-fold predictions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "reports/2026-11-16/provider-v5-data/development-manifest.json.gz"
TRANSFER = ROOT / "reports/2026-11-19/provider-transfer"
MANIFEST_SHA256 = "193b0867600014454ca8f03d49fbd2625c6f497efee030d786d0f395460d6438"
SPLIT_SALT = "v5-local-calibration/20261119"
BUDGET_PERCENT = 10


def group_split(source, held_u):
    groups = sorted({row["group_id"] for row in held_u},
                    key=lambda group: (hashlib.sha256(f"{SPLIT_SALT}/{source}/{group}".encode()).digest(), group))
    return set(groups[:len(groups)//4])


def stricter_cutoff(original, eligible_scores, drawn):
    """Keep no more than floor(10% of drawn U), conservatively excluding score ties."""
    if not eligible_scores or drawn < len(eligible_scores):
        raise ValueError("Need nonempty in-domain calibration and its full input denominator")
    allowed = drawn * BUDGET_PERCENT // 100
    if len(eligible_scores) <= allowed:
        return original
    score = sorted(eligible_scores, reverse=True)[allowed]
    return max(original, math.nextafter(score, math.inf))


def partition_evaluation(draw, calibration_groups):
    calibration = [r for r in draw if r["observed_label"] == 0 and r["group_id"] in calibration_groups]
    evaluation = [r for r in draw if r["group_id"] not in calibration_groups]
    return calibration, evaluation


def operation(rows, scores, max_distance, cutoff):
    counts = {}
    for label, name in ((1, "P"), (0, "U")):
        drawn = [r["id"] for r in rows if r["observed_label"] == label]
        scored = [scores[cid] for cid in drawn if cid in scores]
        within = [r for r in scored if r["domain_distance"] <= max_distance]
        chosen = [r for r in within if r["score"] >= cutoff]
        counts[name] = dict(drawn=len(drawn), scored=len(scored), in_domain=len(within),
                            selected=len(chosen), selected_rate=len(chosen)/len(drawn) if drawn else None)
    return counts


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = gzip.decompress(DEVELOPMENT.read_bytes())
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Frozen development manifest changed")
    rows = {r["id"]: r for r in json.loads(manifest)["records"]}
    hashes = json.loads((TRANSFER / "sha256.json").read_text())
    archive_path = TRANSFER / "folds-and-predictions.tar.gz"
    metrics_path = TRANSFER / "metrics.json"
    for path in (archive_path, metrics_path):
        if sha(path) != hashes[path.name]:
            raise ValueError("Saved transfer input changed: " + path.name)
    previous = json.loads(metrics_path.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(scope="Post-hoc development diagnostic on exposed fold predictions; no new fit or ARC inference",
                    split="One quarter of held U identity groups, ordered by salted SHA256, supplies local calibration. Remove all members of those groups, including P, from evaluation.",
                    salt=SPLIT_SALT, calibration_budget_percent=BUDGET_PERCENT,
                    cutoff="max(original cross-provider cutoff, local conservative cutoff). Only the frozen in-domain scores count toward the cap; all calibration U count in the denominator.",
                    unresolved="No replacement cutoff when calibration has no in-domain U. Record small groups descriptively.",
                    manifest_sha256=MANIFEST_SHA256, transfer_sha256={p.name: sha(p) for p in (archive_path, metrics_path)},
                    source_sha256=sha(Path(__file__)))
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    results = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)

        for source, prior in previous.items():
            held_u = [r for r in rows.values() if r["observed_label"] == 0 and r["source_provider"] == source]
            groups = group_split(source, held_u)
            if not prior["arms"]:
                results[source] = dict(status="no_scores", drawn_U=len(held_u), calibration_groups=len(groups))
                continue
            fold = read(source + "-fold.json")
            draw = [rows[cid] for cid in fold["test_drawn_ids"]]
            observed_ids = {r["id"] for r in draw if r["observed_label"] == 0}
            if observed_ids != {r["id"] for r in held_u}:
                raise ValueError("Source identity split changed")
            calibration, evaluation = partition_evaluation(draw, groups)
            excluded_p = [r["id"] for r in draw if r["observed_label"] == 1 and r["group_id"] in groups]
            partition = dict(calibration_U=[r["id"] for r in calibration], excluded_P=excluded_p,
                             evaluation=[r["id"] for r in evaluation])
            if len(set(partition["evaluation"]) | set(partition["excluded_P"]) | set(partition["calibration_U"])) != len(draw):
                raise ValueError("Duplicate or dropped identity")
            arms = {}
            results[source] = dict(calibration_groups=len(groups), calibration_U=len(calibration),
                                   evaluation_U_groups=len({r["group_id"] for r in evaluation if r["observed_label"]==0}),
                                   excluded_P=len(excluded_p), arms=arms)
            (args.output / (source+"-partition.json")).write_text(json.dumps(partition, indent=2)+"\n")
            for arm, original in prior["arms"].items():
                archive_rows = read(f"{source}-{arm}-predictions.json")
                scores = {r["id"]: r for r in archive_rows}
                if len(archive_rows) != len(scores) or set(scores)-{r["id"] for r in draw}:
                    raise ValueError("Score identity mismatched with the fold")
                if any(not 0 <= r["score"] <= 1 or not math.isfinite(r["domain_distance"]) for r in scores.values()):
                    raise ValueError("Nonfinite score or distance")
                cutoff, radius = original["cutoff"], original["domain_cutoff"]
                baseline = operation(evaluation, scores, radius, cutoff)
                eligible = [scores[r["id"]]["score"] for r in calibration if r["id"] in scores
                            and scores[r["id"]]["domain_distance"] <= radius]
                arms[arm] = result = dict(original_cutoff=cutoff, original=baseline,
                                          local_in_domain_U=len(eligible))
                if not eligible:
                    result["status"] = "no_in_domain_calibration"
                    continue
                new_cutoff = stricter_cutoff(cutoff, eligible, len(calibration))
                calibrated_chosen = operation(calibration, scores, radius, new_cutoff)["U"]["selected"]
                if calibrated_chosen > len(calibration)*BUDGET_PERCENT//100:
                    raise ValueError("Calibration exceeded the empirical budget")
                result.update(status="calibrated", local_cutoff=new_cutoff, local_chosen=calibrated_chosen,
                              adapted=operation(evaluation, scores, radius, new_cutoff))
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
