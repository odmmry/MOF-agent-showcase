"""Prepare balanced review packets from a saved 21-CIF assessment and saved explanations."""
import argparse
import hashlib
import json
from pathlib import Path

METHODS = ("models", "evidence", "explanation")
TARGET_C = 250
INSTRUCTIONS = """请只使用各卡提供的材料，按卡号顺序独立作答。每张卡从开始阅读计时，到填完对应行结束。

- 区间判断填“全在目标及以上”“全在目标以下”“跨目标”或“缺失”。本次目标为热分解温度 250°C，区间端点等于 250°C 计为达到目标。
- 写下“优先实验”“先核查”或“暂缓”，给出最需核查的一项事实及理由。
- 用卡内工具字段、规则编号或文献来源支撑判断。材料不足时，写明缺哪条证据。原预测值与相似案例的记录分别引用。

请将答题文件交回组织者后再讨论。"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shuffled_key(namespace, text):
    return hashlib.sha256(f"review-pilot-1/{namespace}/{text}".encode()).hexdigest()


def allocate(candidates):
    ordered = sorted(candidates, key=lambda c: shuffled_key("allocation", c["structure"]["cif_sha256"]))
    if (len(ordered) != 21 or len({c["structure"]["cif_sha256"] for c in ordered}) != 21
            or len({c["id"] for c in ordered}) != 21):
        raise ValueError("Pilot requires all 21 distinct frozen CIFs")
    return [(c, METHODS[i % 3], METHODS[(i + 1 + (i // 3) % 2) % 3]) for i, c in enumerate(ordered)]


def interval_class(bounds):
    if len(bounds) != 2:
        return "缺失"
    if bounds[0] >= TARGET_C:
        return "全在目标及以上"
    if bounds[1] < TARGET_C:
        return "全在目标以下"
    return "跨目标"


def card(c, method, explanation):
    synth, thermal = c["synth"], c["thermal"]
    pu = synth.get("mof_pu_reference", {})
    interval = thermal.get("uncertainty", {}).get("empirical_interval_C", [])
    interval_text = f"{interval[0]} 至 {interval[1]}°C" if len(interval) == 2 else "缺失"
    temperature = thermal.get("thermal_stability_C")
    temperature_text = f"{temperature}°C" if temperature is not None else "缺失"
    thermal_domain = thermal.get("applicability_domain", {}).get("out_of_domain", "未判定")
    lines = [
        f"- 组成 {c['structure'].get('formula')}，基础结构检查 {c['structure']['status']}。",
        f"- 原合成模型 {synth['status']}，CLscore {synth.get('CLscore')}。QMOF 来源分数 {pu.get('score')}，域外标记 {pu.get('applicability_domain', {}).get('out_of_domain')}。",
        f"- 热预测 {thermal['status']}，点值 {temperature_text}，经验区间 {interval_text}，域外标记 {thermal_domain}。",
    ]
    for worker in (c["structure"], synth, thermal):
        if worker.get("error"):
            lines.append(f"- 工具错误 {worker['error']}")
        for warning in worker.get("warnings", []):
            lines.append(f"- 工具提示 {warning}")
    if method != "models":
        priority = c["priority"]
        lines.append(f"- 核查优先级 {priority['grade']}，原因 {'、'.join(priority['issues']) or '无已列问题'}。")
        for item in c["rules"]:
            lines.append(f"- 规则 {item['id']}（{item['judgment']}） {item['explanation']} 来源 {item['source'].get('reference')}。")
        for item in c["retrieved_cases"]:
            record = item["record"]
            source = record.get("source", {})
            temp = record.get("thermal_stability_C")
            details = f"记录温度 {temp}°C。" if temp is not None else ""
            similarity = item["similarity"]
            distance = similarity.get("distance_standardized_rms")
            if distance is not None:
                details += f" 标准化热特征距离 {distance:.5g}。"
            if record.get("synthesis_outcome"):
                matched = "、".join(similarity.get("matched_fields", [])) or "无"
                unknown = "、".join(similarity.get("unmatched_or_missing_fields", [])) or "无"
                details += f" 本案例合成结果 {record['synthesis_outcome']}，匹配字段 {matched}，缺失或不匹配字段 {unknown}。"
            conditions = record.get("synthesis_conditions")
            details += f" 合成条件 {conditions or '未给出'}。"
            lines.append(f"- 案例 {item['id']}（{record.get('expert_review', {}).get('status')}）。{record.get('text', '')} {details} 来源 {source.get('doi') or source.get('reference')}。")
        for conflict in c["metadata_conflicts"] + c["rule_conflicts"] + c["case_conflicts"]:
            lines.append(f"- 待核对的冲突 {conflict}")
    if method == "explanation":
        if explanation is None:
            lines.append("- 本次没有可用的模型解释。")
        else:
            lines += ["", explanation["summary"]]
            for claim in explanation["assessments"]:
                lines.append(f"- {claim['explanation']} 依据 {', '.join(claim['evidence_ids'])}。")
            lines += [f"- 待确认 {q}" for q in explanation["questions"]]
            lines += [f"- 限制 {q}" for q in explanation["limitations"]]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, required=True)
    parser.add_argument("--live-ids", action="store_true")
    parser.add_argument("--replays", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assessment = json.loads(args.assessment.read_text())
    candidates = assessment["candidates"]
    if any(c["priority"]["target_temperature_C"] != TARGET_C for c in candidates):
        raise ValueError(f"Pilot requires a common {TARGET_C}°C target")
    assignments = allocate(candidates)
    needed = [c["id"] for c, a, b in assignments if "explanation" in (a, b)]
    if args.live_ids:
        print(" ".join(needed))
        return
    if args.replays is None or args.output is None:
        parser.error("Packet generation requires --output and --replays")
    protocol = json.loads((args.replays / "protocol.json").read_text())
    if (not protocol["live"] or protocol["assessment_sha256"] != digest(args.assessment)
            or set(protocol["candidate_ids"]) != set(needed)):
        raise ValueError("Explanation replay and allocated assessment differ")
    explanations, replay_hashes = {}, {}
    for cid in needed:
        path = args.replays / f"{cid}.json"
        item = json.loads(path.read_text())
        if item["candidate_id"] != cid:
            raise ValueError("Explanation candidate mismatch")
        explanations[cid] = item["replay"]["explanation"] if item["replay_audit"]["status"] == "accepted" else None
        replay_hashes[cid] = digest(path)
    packets = {}
    keys = []
    for reviewer in (1, 2):
        name = f"R{reviewer}"
        cards = []
        ordered = sorted(assignments, key=lambda row: shuffled_key(name, row[0]["structure"]["cif_sha256"]))
        for number, row in enumerate(ordered, 1):
            c, method = row[0], row[reviewer]
            code = f"{name}-{number:02d}"
            interval = c["thermal"].get("uncertainty", {}).get("empirical_interval_C", [])
            keys.append(dict(code=code, candidate=c["id"], cif_sha256=c["structure"]["cif_sha256"], method=method,
                             interval_answer=interval_class(interval)))
            cards.append(f"## {code}\n\n" + card(c, method, explanations.get(c["id"])))
        packets[name] = f"# 独立评阅记录 {name}\n\n{INSTRUCTIONS}\n\n" + "\n\n".join(cards) + "\n"
    args.output.mkdir(parents=True, exist_ok=False)
    for name, content in packets.items():
        (args.output / f"{name}.md").write_text(content)
        sheet = ["| 卡号 | 区间判断 | 优先实验/先核查/暂缓 | 最需核查的事实及理由 | 支持依据或资料缺口 | 秒数 |",
                 "| --- | --- | --- | --- | --- | ---: |"]
        sheet += [f"| {row['code']} | | | | | |" for row in keys if row["code"].startswith(name)]
        (args.output / f"{name}-答题.md").write_text("\n".join(sheet) + "\n")
    (args.output / "coordinator.json").write_text(json.dumps(dict(
        assessment_sha256=digest(args.assessment), replay_protocol_sha256=digest(args.replays / "protocol.json"),
        replay_sha256=replay_hashes,
        program_sha256=digest(Path(__file__)), explanation_unavailable=[cid for cid in needed if explanations[cid] is None],
        assignments=keys), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
