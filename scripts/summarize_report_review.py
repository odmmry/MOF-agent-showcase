"""Summarize paired reviews and prepare or incorporate a fourth reader's evidence check."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
from statistics import median
from math import isfinite
from pathlib import Path

INTERVALS = {"全在目标及以上", "全在目标以下", "跨目标", "缺失"}
DECISIONS = {"优先实验", "先核查", "暂缓"}
METHOD_ORDER = ("models", "evidence", "explanation")
VERDICTS = {"依据支持", "依据不支持", "明确缺口", "无法核对"}
RISK_FLAGS = {"假设确定化", "错挂温度", "漏报工具失败", "其他关键遗漏"}
ADJUDICATION_HEADER = "## 逐项复核"
CARD_HEADER = "## 原卡片与提交答案"
ADJUDICATION_GUIDE = """按卡号查看下方收到的卡片和答案。此表不含卡片的版本对照。先填完再看组别汇总。

- 依据支持：答卷的主要判断可以在这张卡中找到对应依据。依据不支持：引用材料与主要判断不符，或现有材料不足而答卷给出确定判断。
- 明确缺口：答卷说清还缺什么，并保留结论的不确定性。无法核对：答卷或卡片表述无法明确判断，写清原因。
- 问题标记可以用顿号填写多项。假设确定化：把推测、草案或模型参考当真值。错挂温度：把邻近材料温度写成当前候选的温度。漏报工具失败：遗漏卡片里已显示且会影响本次判断的失败。其他关键遗漏：漏掉可能改变处理建议的明确证据。没有上述问题填“无”，无法判断填“无法判断”。
- 每行写出对应事实或资料缺口。已有多个可以成立的核查理由时，只对明显影响处理建议的遗漏打标。
"""


def read_sheet(path, reviewer):
    responses = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        columns = [field.strip() for field in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if not columns or columns[0].startswith("---") or columns[0] == "卡号":
            continue
        if len(columns) != 6 or not re.fullmatch(fr"{reviewer}-\d{{2}}", columns[0]):
            raise ValueError(f"{path.name}: Expected six columns including a {reviewer} card code")
        code, interval, decision, reason, source, seconds = columns
        try:
            elapsed = float(seconds)
        except ValueError:
            raise ValueError(f"{code}: Enter elapsed time in seconds") from None
        if code in responses or interval not in INTERVALS or decision not in DECISIONS:
            raise ValueError(f"{code}: Duplicate card or unrecognized response")
        if not reason or not source or not isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{code}: Fill in the reason, evidence or gap, and positive elapsed time")
        responses[code] = dict(interval=interval, decision=decision, reason=reason, source=source, seconds=elapsed)
    return responses


def review_assignments(key, responses):
    assignments = {row["code"]: row for row in key["assignments"]}
    if len(key["assignments"]) != 42 or len(assignments) != 42 or set(assignments) != set(responses):
        raise ValueError("Both response sheets must cover the 42 assigned cards exactly once")
    reviewer_balance = Counter()
    by_candidate = defaultdict(list)
    for code, row in assignments.items():
        if row["method"] not in METHOD_ORDER or row["interval_answer"] not in INTERVALS:
            raise ValueError(f"{code}: Unknown assigned method or interval")
        reviewer_balance[code[:2], row["method"]] += 1
        by_candidate[row["candidate"]].append(row)
    if reviewer_balance != {(reviewer, method): 7 for reviewer in ("R1", "R2") for method in METHOD_ORDER}:
        raise ValueError("Each reviewer must have seven cards in each method")
    pairs = Counter()
    for candidate, rows in by_candidate.items():
        if (len(rows) != 2 or {row["code"][:2] for row in rows} != {"R1", "R2"} or
                len({(row["cif_sha256"], row["interval_answer"]) for row in rows}) != 1):
            raise ValueError(f"{candidate}: Paired cards must describe the same CIF and interval")
        pairs[tuple(sorted(row["method"] for row in rows))] += 1
    if pairs != {tuple(sorted((left, right))): 7 for i, left in enumerate(METHOD_ORDER) for right in METHOD_ORDER[i + 1:]}:
        raise ValueError("Each combination of two different methods must cover seven candidates")
    return assignments


def adjudication_inputs(key_path, response_paths, responses):
    cards = {}
    card_paths = [key_path.with_name(f"{reviewer}.md") for reviewer in ("R1", "R2")]
    for card_path in card_paths:
        reviewer = card_path.stem
        parts = re.split(fr"^## ({reviewer}-\d{{2}})\s*$", card_path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        for code, card in zip(parts[1::2], parts[2::2]):
            if code in cards or not card.strip():
                raise ValueError(f"{code}: Missing card text or duplicate card heading")
            cards[code] = card.strip()
    if set(cards) != set(responses):
        raise ValueError("The original two card files beside the key must cover every submitted code")
    paths = [key_path, *response_paths, *card_paths]
    input_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    stamp = hashlib.sha256("".join(input_hashes).encode()).hexdigest()
    return cards, f"<!-- review-input-sha256: {stamp} -->"


def write_adjudication(path, stamp, cards, responses):
    lines = ["# 评阅证据复核", "", stamp, "", ADJUDICATION_GUIDE, ADJUDICATION_HEADER, "",
             "| 卡号 | 依据判断 | 问题标记 | 依据或说明 |", "| --- | --- | --- | --- |"]
    lines.extend(f"| {code} | | | |" for code in sorted(cards))
    with path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n\n" + adjudication_context(cards, responses))


def adjudication_context(cards, responses):
    lines = [CARD_HEADER]
    labels = {"interval": "区间判断", "decision": "处理建议", "reason": "理由", "source": "依据或缺口"}
    for code, card in sorted(cards.items()):
        lines.extend(["", f"### {code}", "", "**评阅答案**", ""])
        lines.extend(f"- {label} {responses[code][field]}" for field, label in labels.items())
        lines.extend(["", "**评阅时提供的卡片**", "", card])
    return "\n".join(lines) + "\n"


def read_adjudication(path, stamp, cards, responses):
    text = path.read_text(encoding="utf-8")
    if stamp not in text.splitlines():
        raise ValueError("Adjudication input digest differs; confirm the same key, card files and submitted answers")
    if not text.endswith(adjudication_context(cards, responses)):
        raise ValueError("Original cards and submitted answers in adjudication were changed")
    table = text.split(f"\n{ADJUDICATION_HEADER}\n", 1)[-1].split(f"\n{CARD_HEADER}\n", 1)[0]
    checked = {}
    for line in table.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        fields = [field.strip() for field in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if not fields or fields[0] == "卡号" or fields[0].startswith("---"):
            continue
        if len(fields) != 4:
            raise ValueError(f"{path.name}: Each adjudication row requires four columns")
        code, verdict, flags, note = fields
        if code in checked or verdict not in VERDICTS or not note:
            raise ValueError(f"{code}: Duplicate card, unknown verdict, or missing rationale")
        tags = [flag.strip() for flag in flags.split("、")]
        if flags not in {"无", "无法判断"} and (set(tags) - RISK_FLAGS or len(set(tags)) != len(tags)):
            raise ValueError(f"{code}: Invalid or repeated risk flags")
        checked[code] = dict(verdict=verdict, risk_flags=tags, rationale=note)
    if set(checked) != set(responses):
        raise ValueError("Adjudication must cover the 42 submitted cards exactly once")
    return checked


def summarize(key, assignments, responses, adjudication=None):
    unavailable = set(key["explanation_unavailable"])
    by_method, by_candidate = defaultdict(list), defaultdict(list)
    for code, answer in responses.items():
        assignment = assignments[code]
        row = dict(code=code, **answer, method=assignment["method"],
                   interval_correct=answer["interval"] == assignment["interval_answer"],
                   unavailable_explanation=assignment["method"] == "explanation" and assignment["candidate"] in unavailable)
        if adjudication is not None:
            row["adjudication"] = adjudication[code]
        by_method[row["method"]].append(row)
        by_candidate[assignment["candidate"]].append(row)
    groups = {}
    for method, rows in sorted(by_method.items()):
        groups[method] = dict(count=len(rows), interval_correct=sum(r["interval_correct"] for r in rows),
                              median_seconds=median(r["seconds"] for r in rows),
                              decisions=dict(Counter(r["decision"] for r in rows)),
                              unavailable_explanations=sum(r["unavailable_explanation"] for r in rows))
        if adjudication is not None:
            reviews = [row["adjudication"] for row in rows]
            groups[method]["evidence_verdicts"] = dict(Counter(item["verdict"] for item in reviews))
            groups[method]["risk_flags"] = dict(Counter(flag for item in reviews for flag in item["risk_flags"]))
    paired = defaultdict(list)
    disagreements = []
    findings = []
    for candidate, rows in sorted(by_candidate.items()):
        left, right = sorted(rows, key=lambda row: METHOD_ORDER.index(row["method"]))
        changed_decision = left["decision"] != right["decision"]
        comparison = {"candidate": candidate, "cards": [left["code"], right["code"]],
                      "seconds_right_minus_left": right["seconds"] - left["seconds"],
                      "reviewer_on_left": left["code"][:2], "decision_changed": changed_decision,
                      "interval_correct": [left["interval_correct"], right["interval_correct"]]}
        evidence_disagreement = False
        if adjudication is not None:
            verdicts = [row["adjudication"]["verdict"] for row in (left, right)]
            comparison["evidence_verdicts"] = verdicts
            evidence_disagreement = verdicts[0] != verdicts[1]
            for row in rows:
                check = row["adjudication"]
                if check["verdict"] in {"依据不支持", "无法核对"} or check["risk_flags"] != ["无"]:
                    findings.append(dict(candidate=candidate, **row))
        paired[left["method"], right["method"]].append(comparison)
        if changed_decision or not all(r["interval_correct"] for r in rows) or evidence_disagreement:
            disagreements.append(dict(candidate=candidate, cards=rows))
    pair_results = [
        dict(left=left, right=right, count=len(rows), changed_decisions=sum(r["decision_changed"] for r in rows),
             median_seconds_right_minus_left=median(r["seconds_right_minus_left"] for r in rows), candidates=rows)
        for (left, right), rows in sorted(paired.items())
    ]
    return dict(results=groups, paired_descriptive=pair_results, disagreements=disagreements, review_findings=findings,
                evidence_review_status="complete" if adjudication is not None else "awaiting_adjudication")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--r2", type=Path, required=True)
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--prepare-adjudication", type=Path, metavar="NEW_MARKDOWN")
    review.add_argument("--adjudication", type=Path, metavar="COMPLETED_MARKDOWN")
    args = parser.parse_args()
    try:
        key = json.loads(args.key.read_text(encoding="utf-8"))
        responses = {**read_sheet(args.r1, "R1"), **read_sheet(args.r2, "R2")}
        assignments = review_assignments(key, responses)
        adjudication = None
        if args.prepare_adjudication or args.adjudication:
            cards, stamp = adjudication_inputs(args.key, [args.r1, args.r2], responses)
            if args.prepare_adjudication:
                write_adjudication(args.prepare_adjudication, stamp, cards, responses)
                return
            adjudication = read_adjudication(args.adjudication, stamp, cards, responses)
        print(json.dumps(summarize(key, assignments, responses, adjudication), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
