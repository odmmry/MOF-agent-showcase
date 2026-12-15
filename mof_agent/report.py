"""Render verified numerical facts and locally validated model explanations."""
import html
from pathlib import Path


TOPICS = {"structure": "结构", "synthesis": "合成", "thermal": "热稳定性", "evidence": "证据"}
TEMPERATURE_TARGET_LABELS = {
    "interval_at_or_above": "经验区间全在目标及以上",
    "interval_below": "经验区间全在目标以下",
    "interval_crosses": "经验区间跨过或接触目标，需补充证据",
    "point_at_or_above": "只有点预测，点值达到目标，区间未知",
    "point_below": "只有点预测，点值低于目标，区间未知",
    "unavailable": "缺少温度结果",
}
EXACT_CASE_CONDITION_LABELS = {
    "not_requested": "相同 CIF 的历史记录，本次未提供条件对照。",
    "match_on_provided_fields": "相同 CIF，所填字段与案例记录相同。其余实验条件仍需核查。",
    "different_fields": "相同 CIF，至少一个所填条件与案例不同。此案例的结果仅对应其历史条件。",
    "incomplete_fields": "相同 CIF，但至少一个所填条件无法对照。条件适用性待核查。",
}
JUDGMENTS = {"supported": "有支持依据", "risk": "需注意", "unknown": "信息不足", "conflict": "证据冲突"}


def text(value):
    value = html.escape(str(value), quote=False)
    for char in ["\\", "`", "*", "_", "[", "]", "|", "#"]:
        value = value.replace(char, "\\" + char)
    return value.replace("\n", " ")


def score(value, digits=4):
    return "未知" if value is None else f"{value:.{digits}f}"


def source_score(value):
    label = score(value)
    if value is not None and 0 < value < 1 and label in {"0.0000", "1.0000"}:
        label = f"{value:.8g}"
        if label == "1":
            label = f"1 - {1 - value:.3g}"
    return label


def reference_label(reference):
    if reference.get("status") != "success":
        return "未知"
    label = source_score(reference.get("score"))
    if reference.get("applicability_domain", {}).get("out_of_domain"):
        label += "（域外，不用于排序）"
    elif reference.get("ranking_eligible") is False:
        label += "（旧图参考，不用于排序）"
    return label


def thermal_variant_lines(variant, goal):
    snapshot = variant["input_snapshot"]
    structure = variant["structure"]
    prediction = variant["prediction"]
    lines = ["### 处理版 CIF 的独立热预测", "",
             "此处结果只对应下面所列处理版。主表、分级和候选排序使用原件结果。",
             "- 声明出处 " + text(variant["source"]),
             "- 声明的处理说明 " + text(variant["description"]),
             "- 处理版输入状态 " + text(snapshot["status"])]
    if "file" in snapshot:
        lines.append(f"- 输入快照 `{snapshot['file']}`，SHA-256 `{structure['cif_sha256']}`")
    if structure.get("formula"):
        lines.append("- 处理版解析组成 " + text(structure["formula"]))
    status = prediction["status"]
    lines.append("- 热预测状态 " + text(status))
    if status == "success":
        lines.append("- 分解温度估计 " + score(prediction["thermal_stability_C"], 2) + " °C")
        interval = prediction.get("uncertainty", {}).get("empirical_interval_C")
        if interval:
            lines.append(f"- 经验区间 [{interval[0]:.2f}, {interval[1]:.2f}] °C，仍需实测核查")
        domain = prediction.get("applicability_domain", {}).get("out_of_domain")
        lines.append("- 热描述符适用域 " + {True: "域外", False: "域内", None: "未知"}[domain])
    else:
        lines.append("- 温度未知。" + text(prediction.get("error") or prediction.get("reason") or "缺少可用的热预测"))
    if structure.get("error"):
        lines.append("- 处理版结构检查 " + text(structure["error"]))
    if goal is not None:
        relation = variant["temperature_target"]["relation"]
        lines.append(f"- 最低目标 {goal}°C。{TEMPERATURE_TARGET_LABELS[relation]}。")
    if prediction.get("input_preprocessing"):
        lines.append("- 热工具另行尝试等价格式回退。回退输入和哈希见 JSON。")
    lines.extend("- 热工具警告 " + text(warning) for warning in prediction.get("warnings", []))
    return lines + [""]


def write_report(path, result):
    lines = ["# MOF 候选辅助评估报告", "", "状态：" + result["status"], "",
             "分级表示实验核查优先级；CLscore 和 MOF P/U 来源分数均不是实验合成成功概率。完整结构、工具结果、引用和版本见同目录 assessment.json。", ""]
    snapshot = result.get("knowledge_snapshot")
    if snapshot:
        lines += [f"本批候选使用同一版知识库。有效记录 {snapshot['active_records']} 条，摘要 `{snapshot['sha256']}`。", ""]
    thermal_column = "原件热稳定性预测" if any("thermal_variant" in c for c in result["candidates"]) else "热稳定性预测"
    lines += [f"| 排序 | 候选 | 分级 | CLscore | MOF P/U 参考 | {thermal_column} / °C |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for c in result["candidates"]:
        reference = c['synth'].get('mof_pu_reference', {})
        lines.append(f"| {c['priority']['rank']} | {text(c['display_name'])} | {c['priority']['grade']} | {source_score(c['synth'].get('CLscore'))} | {reference_label(reference)} | {score(c['thermal'].get('thermal_stability_C'),2)} |")
    lines += ["", "排序规则：先比较分级和风险项数量；同组全部候选均有同一模型、可用于当前图策略排序的域内 P/U 参考时才比较该分数，否则全组使用相同结构分数模型，仍不可比则不按合成分数排序。热结果也需同一模型且域内；全部有区间时比较下界，否则全组比较点预测。同分按输入 ID。不同图策略的成功研究参考及其域外标志不参与当前分级或排序；配置工具失败仍明确标记。两个合成分数都不是实验成功概率。", ""]
    for c in result["candidates"]:
        lines += ["## " + text(c["display_name"]), "", "优先级：" + c["priority"]["grade"] + " — " + c["priority"]["label"], ""]
        for issue in c["priority"]["issues"]:
            lines.append("- " + text(issue))
        if c["priority"]["issues"]:
            lines.append("")
        snapshot = c.get("input_snapshot", {})
        if snapshot.get("status") == "rejected":
            lines += ["未进入科学计算的原始输入已保存于 `" + snapshot["file"] + "`。", ""]
        for issue in c.get("metadata_conflicts", []):
            observed = text(", ".join(issue["structure"]) or "未检出金属")
            if issue["field"] == "material_id":
                expected = text(", ".join(issue["reference_metals"]))
                example = issue["example_case"]
                lines += [f"- 材料声明 {text(issue['metadata'])}。文献记录的金属为 {expected}，CIF 解析为 {observed}。"
                          f"已排除 {issue['excluded_cases']} 条依赖该材料声明的案例；例证 {text(example['id'])} "
                          f"（版本 {example['revision']}）。"]
            elif issue["field"] == "metal_nodes":
                declared = text(", ".join(issue["metadata"]))
                lines += [f"- 声明的金属元素为 {declared}，CIF 解析为 {observed}。依赖冲突字段的规则保留为未知。"]
        if c.get("metadata_conflicts"):
            lines.append("")
        basis = c["priority"].get("ranking_basis")
        if basis:
            names = {"mof_pu_reference": "同一模型的域内 P/U 来源参考", "legacy_CLscore": "同一原模型的 CLscore（跨领域参考）",
                     "stable_CLscore": "同一原权重与稳定图策略的 CLscore（跨领域参考）",
                     "none": "不参与数值排序", "interval_lower_bound": "同一热模型的经验区间下界", "point_prediction": "同一热模型的点预测"}
            lines += ["本组排序依据：合成 — " + names[basis["synthesis"]] + "；热稳定性 — " + names[basis["thermal"]] + "。", ""]
        interval = c["thermal"].get("uncertainty", {}).get("empirical_interval_C")
        if interval:
            lines += [f"温度经验区间：[{interval[0]:.2f}, {interval[1]:.2f}] °C；它较宽，且不具有严格独立校准保证。", ""]
        target = c["priority"].get("temperature_target")
        if target:
            goal = c["priority"]["target_temperature_C"]
            lines += [f"以 {goal}°C 为最低目标。{TEMPERATURE_TARGET_LABELS[target['relation']]}。"]
            if target["domain"] == "outside":
                lines += ["描述符位于热模型适用域之外，应核查实测证据。"]
            elif target["domain"] == "unknown" and target["relation"] != "unavailable":
                lines += ["热模型适用域未知，需核查。"]
            lines += [""]
        lines += ["工具状态：可合成性 " + text(c["synth"].get("status")) + "；热稳定性 " + text(c["thermal"].get("status")) + "。", ""]
        if c["thermal"].get("geometry_failure", {}).get("reason") == "voronoi_volume_consistency":
            lines += ["Zeo++ 在 Voronoi 分解体积一致性检查处中止。缺少可用的热预测，"
                      "工具记录的两种体积见 JSON 中 geometry_failure。", ""]
        if c["synth"].get("graph_policy"):
            lines += ["图构建策略：" + text(c["synth"]["graph_policy"]) + "。策略版本属于预测来源的一部分。", ""]
        sampling = c["thermal"].get("geometry_random_policy")
        if sampling:
            lines += ["热几何采样配置：" + text(sampling.get("name", "unknown")) +
                      ("（实验配置，单独保留配置风险）。" if sampling.get("experimental") else "。"), ""]
        preprocessing = c["thermal"].get("input_preprocessing")
        if preprocessing:
            if preprocessing.get("kind") == "rac_symmetry_expansion":
                lines += ["原始 CIF 的不对称位点表触发 RAC 索引越界。系统核对晶胞与位点后，"
                          "用等价的完整 P1 晶胞重算几何和 RAC。这次重算的状态及输入哈希见 JSON。", ""]
            else:
                lines += ["热工具曾拒绝原始文件格式，已尝试保持晶胞与位点坐标的等价 P1 格式；转换与工具输入哈希见 JSON。", ""]
        quality = c.get("structure_checks", {})
        if quality.get("status") not in {None, "disabled"}:
            lines += ["MOFChecker 结构检查：" + text(quality.get("status")) + "；完成 " + text(quality.get("completed_checks", 0)) + "/11 项启发式检查。", ""]
            for item in quality.get("findings", []):
                lines.append("- " + text(item))
            if quality.get("error"):
                lines.append("- " + text(quality["error"]))
            graph = quality.get("checks", {}).get("has_3d_connected_graph", {})
            if graph.get("status") == "success":
                lines += ["三维图连通性：" + ("检测到" if graph["value"] else "未检测到") + "。低维框架也可能有效；此检查不识别具体拓扑或证明合成成功。"]
            lines.append("")
        for name in ["structure", "synth", "thermal"]:
            if c[name].get("error"):
                lines += [text(name + ": " + c[name]["error"]), ""]
            for warning in c[name].get("warnings", []):
                lines += ["- " + text(name + " 警告：" + warning)]
        lines.append("")
        reference = c["synth"].get("mof_pu_reference", {})
        if reference.get("status") == "success":
            lines += ["MOF P/U 参考适用范围：" + text(reference["validation_scope"]) + "。它区分已报道/假设来源，未校准实验成功概率；任意 CIF 是否符合训练预处理域尚未独立核实。", ""]
            if reference.get("ranking_eligible") is False:
                lines += ["该参考按自身冻结的旧图输入独立计算，与当前结构分数的图策略不同，仅展示研究参考，不参与本轮排序。", ""]
        elif reference:
            lines += ["MOF P/U 参考状态：" + text(reference.get("status")) + "；" + text(reference.get("error", "未知")), ""]
        diagnostic = c.get("distance_diagnostic", {})
        if diagnostic.get("status") == "success":
            lines += [f"距离模型研究分数：{diagnostic['score']:.6f}。仅区分已报道与未验证来源，适用域未知，"
                      "不代表实验成功率，不参与分级和排序。", ""]
        elif diagnostic:
            lines += ["距离模型无分数，原因见 JSON。" + text(diagnostic.get("error", "")), ""]
        llm = c["llm"]
        if llm["status"] == "success":
            explanation = llm["explanation"]
            lines += [text(explanation["summary"]), ""]
            for item in explanation["assessments"]:
                lines.append("- " + text(TOPICS[item["topic"]] + " / " + JUDGMENTS[item["judgment"]] + "：" + item["explanation"]) + "（" + text(", ".join(item["evidence_ids"])) + "）")
            lines += ["", "待验证问题：", ""]
            lines += ["- " + text(q) for q in explanation["questions"]]
            lines += ["", "限制：", ""]
            lines += ["- " + text(q) for q in explanation["limitations"]]
        else:
            lines += ["LLM 解释状态：" + text(llm["status"]) + "；" + text(llm.get("error", llm.get("reason", "")))]
        lines += ["", "引用案例与规则：", ""]
        references = [f for f in c["evidence"] if f.get("kind") in {"case", "rule"}]
        for fact in references:
            source = fact.get("source", {})
            url = source.get("url")
            label = text(source.get("doi", source.get("reference", "出处未知")))
            link = f"[{label}](<{url}>)" if url and "<" not in url and ">" not in url else label
            lines.append("- " + text(fact["id"]) + "：" + link + "；" + text(fact["data"].get("title", fact["data"].get("explanation", ""))))
            if fact["kind"] == "rule" and fact["data"].get("unavailable_fields"):
                lines.append("  规则条件仍待核查，受影响字段 " + text(", ".join(fact["data"]["unavailable_fields"])) + "。")
            if fact["kind"] == "case":
                phase_table = source.get("phase_table_url")
                if (isinstance(phase_table, str) and phase_table.startswith(("https://", "http://")) and
                        not any(ch.isspace() or ch in "<>" for ch in phase_table)):
                    lines.append(f"  [作者的物相拟合表](<{phase_table}>)")
                if fact["data"].get("conditions_summary"):
                    lines.append("  文献条件（仅对应原文样品，未确认可迁移到候选）：" + text(fact["data"]["conditions_summary"]))
                similarity = fact.get("similarity", {})
                if similarity.get("missing_case_metals"):
                    lines.append("  同哈希历史记录列出的金属 " + text(", ".join(similarity["missing_case_metals"])) +
                                 " 未在本次 CIF 解析中出现。记录保留待核对，暂不提供合成支持。")
                scope = similarity.get("condition_scope")
                if similarity.get("exact_cif_hash") and scope in EXACT_CASE_CONDITION_LABELS:
                    lines.append("  " + EXACT_CASE_CONDITION_LABELS[scope])
                conditions = similarity.get("condition_comparison")
                if conditions:
                    lines.append("  条件对照：差异字段=" + text(", ".join(conditions["different_fields"]) or "未发现已比较字段差异") +
                                 "；未知/不可比较=" + text(", ".join(conditions["unknown_fields"]) or "无") +
                                 "；固定尺度距离=" + score(conditions["mean_fixed_scale_l1"]) + "（仅描述差异，不预测成功率；逐项数值见JSON）。")
                if similarity.get("selection_reason"):
                    lines.append("  额外展示此记录，以保留相同 CIF 的不同结果、审阅状态或条件对照。")
                if "distance_standardized_rms" in similarity:
                    names = [item["feature"] for item in similarity.get("largest_standardized_differences", [])]
                    lines.append("  描述符距离：" + score(similarity["distance_standardized_rms"]) + "；主要差异字段：" + text(", ".join(names) or "未记录") + "。节点、配体、拓扑及合成条件是否相同仍需核对。")
                else:
                    identity = {
                        "same_bytes": "CIF 哈希相同。", "different_bytes": "CIF 哈希不同，文件字节不同。",
                        "not_comparable": "缺少可比 CIF 哈希，文件身份未核实。",
                    }.get(similarity.get("cif_identity"), "")
                    lines.append("  已匹配元数据：" + text(", ".join(similarity.get("matched_fields", [])) or "无") +
                                 "；其他差异和缺失见 JSON 中 comparisons。" + identity)
        if not references:
            lines.append("- 未检索到可引用的案例或规则；具体合成条件仍未知。")
        lines.append("")
        if "thermal_variant" in c:
            lines.extend(thermal_variant_lines(c["thermal_variant"], c["priority"].get("target_temperature_C")))
    lines += ["## 统一限制", ""] + ["- " + text(item) for item in result["limitations"]]
    Path(path).write_text("\n".join(lines) + "\n")
