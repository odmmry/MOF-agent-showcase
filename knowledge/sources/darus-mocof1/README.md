# MOCOF-1 条件与粉末衍射证据

实验数据由 Felix Neubauer、Kenichi Endo、Frederic Bender、Esengül Çiftçi、Niels Hansen、Simon Krause、Benjamin Uekermann 和 Jürgen Pleiss（2026）公开。参数 JSON 来自 DaRUS V1，采用 CC BY 4.0。目标相数值从作者论文指定提交 `60a2682f224cea4965bd7f4b7c989ce2ad7b1812` 的相拟合表按实验号提取。仓库保存参数原文件，以及只含实验号、目标相份额或空值的提取结果。[论文](https://doi.org/10.1021/acs.jcim.6c00542) · [数据集](https://doi.org/10.18419/DARUS-5695) · [许可](https://creativecommons.org/licenses/by/4.0/) · [作者相拟合表](https://github.com/FAIRChemistry/mof-synthesis-data-modeling/blob/60a2682f224cea4965bd7f4b7c989ce2ad7b1812/scripts/pxrd_analysis/data/phase_molar-fractions.csv)

参数与拟合表的 183 个实验号完全一致。180 份具有拟合值，其中 141 份目标相份额为正，39 份为零。剩余 KE-047、KE-062、KE-113 在拟合表中为空，作者表征索引也没有对应 PXRD 路径。已核对其余 180 份的索引均能对应作者发布归档中的测量文件。[表征索引](https://darus.uni-stuttgart.de/file.xhtml?fileId=478910&version=1.0) · [衍射数据归档](https://darus.uni-stuttgart.de/file.xhtml?fileId=478922&version=1.0)

拟合值为作者利用参考谱对实测 PXRD 作出的相份额估计。零表示该次拟合没有分配到目标相。空值表示拟合证据缺失。相份额和原表残余项不能直接用于判断纯度、产率或结果是否可以复做，保留作者的目标相数值及舍入。条目均为可追溯草案，`synthesis_outcome=unknown`。候选明确填 `material_id=MOCOF-1` 才会检索，材料声明与 CIF 身份仍需核对。

单位归一化采用 μmol 到 mmol、μL 到 mL、小时到分钟。对照增加醛前驱体标签、水用量和调节剂用量。前驱体标签沿用作者的分子式字段，按字面比较。溶剂对照比较名称和总量，各组分实际体积列在报告中。脱气、活化、溶剂比例和其他添加剂仍需另行查原参数。KE-113 原表的四项用量为 -1，比较时缺省并在摘要标为未记录。

## 重建与增量导入

```bash
python3 scripts/build_mocof1_knowledge.py --output outputs/darus-mocof1-rebuilt.jsonl
cmp outputs/darus-mocof1-rebuilt.jsonl knowledge/darus_mocof1_cases.jsonl
```

从作者相拟合表重算提取结果时，下载原 CSV 后使用 `python3 scripts/build_mocof1_knowledge.py --extract-phase-facts 原始相拟合表.csv --output outputs/target-phase-check.json` 并对照 `target_phase_facts.json`。输入文件 SHA-256 及提取结果摘要写在构建脚本中。

使用新配置启动空知识库会载入这些记录。已使用的库可用实际数据库路径增量导入。

```bash
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite import \
  --file knowledge/darus_mocof1_cases.jsonl --actor darus-mocof1-source-import
```
