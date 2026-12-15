# 案例与规则

`thermal_training_cases.jsonl` 由作者公开的 [MOFSimplify 数据](https://zenodo.org/records/5737968)导出，仅包含 2005 条训练案例；保留材料 ID、温度、原论文 DOI、数据来源和分区。署名：Nandy 等，MOFSimplify 数据（2021），Scientific Data 9, 74（2022）；许可 CC BY 4.0。逐文件来源校验见 `reports/2026-11-09/thermal-benchmark/data_provenance.json`。这些是文献温度案例，没有当前项目专家确认的合成配方。

`literature_rules.jsonl` 是有出处的规则草案。草案会展示给使用者，但不会作为已获专家认可的结论参与排序。专家确认需记录 reviewer、reviewed_at 和出处；系统记录录入者的声明与版本，不独立认证专家身份。

`literature_synthesis_cases.jsonl` 增加两条原始论文的自撰事实摘要：ZIF-8 的文献合成条件、Zn–BDC 体系因条件不同走向 MOF-2/MOF-5 的案例。它们带 DOI、章节和条件摘要，仍为项目专家未确认的草案；没有与输入 CIF 做同一实验样品认定，也不把中间体或其他产物编码成普遍失败标签。来源：Park 等，PNAS 2006，10.1073/pnas.0602439103；Xing 等，Nature Communications 2019，10.1038/s41467-019-11564-4。

已有 SQLite 不会自动重放新种子；用 `knowledge import --file knowledge/literature_synthesis_cases.jsonl --actor 录入者` 显式增量导入，重复 ID 会被拒绝。新建本机配置可把该 JSONL 加入 `knowledge_seeds`。

共享源文件通过 Git/PR 维护，本机 SQLite 是派生工作库。使用 `mof-agent knowledge` 录入、更新、检索、查看历史、归档或导出 JSONL。更新必须提供预期版本，避免覆盖他人的修改；归档可恢复，历史保留。

参考数据中的测试/验证案例不能混入用于监督评估的检索训练库。不同材料的相似案例不等于当前候选真值；引用温度数据也不能证明其合成条件可迁移。
