# DaRUS 铁–对苯二甲酸实测条件

原表来自 Felix Neubauer、Kenichi Endo、Frederic Bender、Esengül Çiftçi、Niels Hansen、Simon Krause、Benjamin Uekermann 和 Jürgen Pleiss（2026），*Data models, synthetic procedures, PXRD patterns, and analysis results for “Data-Model-Driven Management and Analysis of MOF Synthesis Data”*，DaRUS V1.0，CC BY 4.0。保留数据署名、原始 CSV 和逐次实验编号。[数据集](https://doi.org/10.18419/DARUS-5695) · [原表及版本](https://darus.uni-stuttgart.de/file.xhtml?fileId=478901&version=1.0) · [许可](https://creativecommons.org/licenses/by/4.0/) · [论文](https://doi.org/10.1021/acs.jcim.6c00542)

`Fe-terephthalateRaw.csv` 保留 DaRUS 原始文件字节，SHA-256 为 `647937b28ceddf11d7ace1bb6623d19b4f65b37e9107b1e37981f415e748ec33`。与作者论文指定的 Git 提交 `60a2682f224cea4965bd7f4b7c989ce2ad7b1812` 中同一 CSV 字节一致。[作者版本](https://github.com/FAIRChemistry/mof-synthesis-data-modeling/tree/60a2682f224cea4965bd7f4b7c989ce2ad7b1812/data)

共七次实验。原表给四次标记相纯，给三次标记混相。每次混相的两个物相各有一个检索条目，两条共用同一来源实验编号。派生的 10 条记录对应七次实验。实测条件可按显式材料声明 `MIL-88B(Fe)`、`MIL-101(Fe)`、`MIL-53(Fe)` 或 `MIL-68(Fe)` 检索。声明和 CIF 身份需另行核对，记录也没有绑定任何候选 CIF 哈希。实验结果按作者物相判定保留，条目仍为待专家确认的草案，结构级 `synthesis_outcome` 为 `unknown`。混相记录也可能含有目标物相。

反应时长按 1 天 = 1440 分钟换算，试剂按原表中的 mmol 和 mL 记录。新支持对照金属前驱体、金属量、溶剂用量、反应容器和调节剂名称，另有既有的温度、时长、配体量和溶剂名称。字面比较保留无水盐和水合盐的差异。调节剂用量显示于来源条件摘要，洗涤和活化条件请查原表。部分字段相符时仍需核对未比较字段。

在项目根目录重建和核对派生记录：

```bash
python3 scripts/build_fe_bdc_knowledge.py --output outputs/darus-fe-bdc-rebuilt.jsonl
cmp outputs/darus-fe-bdc-rebuilt.jsonl knowledge/darus_fe_bdc_cases.jsonl
.venv/bin/python scripts/check_repository_data.py
```

新知识库随当前示例配置或 `mof-agent init` 初始化。已使用的库可指定自己的 DB 文件增量导入。若该源已导入，重复运行会被拦截。历史证据和数据库版本保留。

```bash
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite import \
  --file knowledge/darus_fe_bdc_cases.jsonl --actor darus-fe-bdc-source-import
```
