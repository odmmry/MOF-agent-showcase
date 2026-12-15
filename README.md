# MOF Agent

面向金属有机框架（MOF）的批量候选评估工具。输入晶体结构文件（CIF），系统检查结构质量、计算来源参考分数和热分解温度、检索相似实验案例，并生成带证据的核查优先级报告。

[安装与配置](docs/安装.md) · [三候选示例](examples/delivery-demo/README.md) · [工具接口](docs/Agent工具使用.md) · [模型与评估](docs/评估方法.md)

## 运行示例

按[安装说明](docs/安装.md)准备合成与热预测两个独立环境以及模型资源。以下命令在项目根目录运行，首次创建配置后可复用。每次评估使用新的输出目录。

```bash
.venv/bin/python -m mof_agent init --project-root . --output configs/local.json --offline
.venv/bin/python -m mof_agent doctor --config configs/local.json --no-llm
.venv/bin/python -m mof_agent assess --input data/smoke \
  --metadata examples/candidate_metadata.json --config configs/local.json \
  --target-temperature 300 --output outputs/example --no-llm
```

离线模式无需 API 密钥。元数据可以补充材料名称、金属节点、配体、拓扑和实验条件。省略温度目标时仍可获得热预测。输入包含损坏的 CIF 时，程序会保留失败原因和其他候选的有效结果。

## 输出

| 文件 | 内容 |
| --- | --- |
| `report.md` | 候选顺序、温度区间、风险、参考案例和待核查条件 |
| `assessment.json` | 结构检查、预测值、适用域、证据引用和分级依据 |
| `assessment_manifest.json` | 可用于离线核验的文件摘要 |

## 评估流程

1. **结构检查**　使用 pymatgen 解析 CIF，检查晶胞、组成、占位和原子重叠。可启用 MOFChecker。
2. **模型计算**　PU-CGCNN 提供跨领域参考。热预测使用 Zeo++ 与 RAC 描述符，支持 ANN 和 CatBoost 融合。
3. **证据检索**　从[本地知识库](knowledge/README.md)检索案例，比较有明确单位的条件，保留缺失字段及矛盾证据。
4. **排序与解释**　程序按风险、可比性和预测结果排序。可选大语言模型依据已编号证据生成解释，不改变分数或排序。

来源分类描述结构与已报道或未验证数据的相似性。未验证材料可能合成成功，分数不能解读为实验成功概率。热分解温度和经验区间也不能直接作为安全使用温度。

## 接入与测试

可通过 Python 函数 `mof_agent.assessment.assess_candidates`、[函数工具定义](tools/mof_assess.json)或 [Agent Skill](.agents/skills/mof-assess/SKILL.md) 调用。

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/check_repository_data.py
```

数据来源、许可及署名见 [QMOF](data/models/pu_stable_v1/ATTRIBUTION.json)、[热模型参考数据](data/reference/README.md)与[实验案例](knowledge/README.md)。
