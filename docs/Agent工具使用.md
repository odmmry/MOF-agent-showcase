# Agent 工具与证据库使用

## 配置与运行

先按[安装说明](安装.md)配置两个独立的科学环境及运行资源。

根据本机真实路径修改 `configs/local.json`；配置中的资源路径相对 `project_root`，其本身相对配置文件位置。虚拟环境解释器路径必须保留 `.venv/bin/python` 或 `.venv-thermal/bin/python`，不要换成其最终指向的系统 Python。该本机配置文件被 Git 忽略。

```bash
.venv/bin/python -m mof_agent assess --input data/smoke \
  --metadata examples/candidate_metadata.json --config configs/local.json \
  --output outputs/assessment-new
```

支持一个或多个文件/目录、可选元数据、可选最低目标温度 `--target-temperature`（°C）。输入目录只扫描直接包含的 CIF，文件扩展名大小写均可。当前接口单文件上限 25 MiB；超过 2500 个位点时为限制内存不执行全距离矩阵检查，并明确标记检查未完成。解析、基本组成、有序性和原子重叠检查不构成 MOF 拓扑或实验可合成性认证。

指定最低温度后，报告显示整个经验区间是否在目标及以上、在目标以下，或跨过目标。只有点预测或缺少结果时单独标明。JSON 的 `priority.temperature_target` 同时保存 `relation` 和 `domain`，供调用方读取。即使区间在目标及以上，域外候选仍会提示核查。

`assessment.json` 保存完整数据和证据，`report.md` 是可阅读报告；`tools/` 保留每条工具的输出和日志，`inputs/` 保存通过基础检查后实际送入预测工具的 CIF 副本。顶层状态是 success、partial 或 failed；有输入/工具/必需 LLM 解释失败时 CLI 返回非零，并保留已完成的结果。已有输出目录不会覆盖。主动离线运行使用 `--no-llm`，报告会明确写出解释未执行。

评估目录含 `assessment_manifest.json`。清单覆盖报告、JSON、执行源码、知识引用版本、工具输出、通过检查的 CIF 及可读取但未通过检查的原件。格式回退后的工具实际输入和已记录的失败日志也包含在清单中。打包和校验仅依赖 Python 标准库，在可信仓库副本根目录运行以下命令。已安装项目可以直接使用 `mof-agent pack` 和 `mof-agent verify`。

```bash
python3 -S -m mof_agent pack --assessment outputs/assessment-new \
  --archive outputs/assessment-new.zip
python3 -S -m mof_agent verify --archive outputs/assessment-new.zip
python3 -S -m mof_agent verify --output outputs/assessment-new
```

离线核验可使用 `assess` 或 `pack` 输出的 `manifest_sha256`，用 `--expected-manifest-sha256` 对比。也可用 `--config` 校验配置摘要。完整性通过时仍请查看 `assessment_status`，它保留原评估的 success、partial 或 failed。第一版清单按原覆盖范围核查。

## 同一候选的处理版热预测

已有带出处的去溶剂或其他处理结构时，可在 `--metadata` 或 function tool 的 `metadata_path` 中为候选填一个 `thermal_variant`。`path`（下例中两个路径）可绝对填写，也可相对该 JSON。请将处理版放在主输入扫描目录之外，或用 `--input` 逐个指定原件。

```json
{
  "candidates": [
    {
      "path": "originals/1577388.cif",
      "id": "Mn-DATiNA",
      "thermal_variant": {
        "path": "published/COD-1577388_FSR.cif",
        "source": "https://zenodo.org/records/23540448",
        "description": "DREAMS 发布的同编号 FSR 版本，去除了原件中的 DMF。"
      }
    }
  ]
}
```

处理版先做 CIF、组成、有序性和原子重叠检查，并核对与原件的金属元素是否一致。来源和处理说明由输入方提供，材料身份及两版是否对应同一实验状态需结合出处确认。系统保留原件结果，另一份温度估计、经验区间、警告及 `--target-temperature` 比较写入该候选的 `thermal_variant`。主热结果、案例与规则、LLM 解释、分级和排序均使用原件。已指定的处理版在缺失、拒绝或工具失败时会使批次记为未完全成功。

带处理版的 ZIP 使用第 3 版清单，记录通过或被拒绝的处理版快照、哈希及已有的热计算失败日志。核查命令与旧版相同。

## 大模型配置

使用环境变量 `OPENAI_API_KEY`、`OPENAI_MODEL_ID`、可选的 `OPENAI_BASE_URL`（默认官方 `/v1`）。不要把密钥放进 JSON、Git 或报告。接口使用 Chat Completions 兼容协议，优先采用 [官方结构化输出格式](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat)。

配置的 `llm.response_format` 可为 `json_schema`、`json_object` 或 `text`。选择与服务兼容的格式，客户端会校验输出。

LLM 只解释已有证据，不能改写预测数值或排序。程序校验对象结构、引用 ID、各任务覆盖、数值/URL 改写、明显合成保证，以及已知冲突是否被承认；另由 `critical-evidence-v1` 要求失败、警告、域外、规则风险和草案等关键证据具备对应引用与风险/未知判断。传输最多重试一次，解释校验最多修正一次，总调用最多三次；仍失败则明确标为失败。校验不证明每句化学解释都正确，最终实验结论仍需专业判断。报告中的数字与排序由程序生成。

## 排序与证据语义

| 分级 | 含义 |
| --- | --- |
| A | 工具完整且有已确认的合成支持依据，仍待实验验证。 |
| B | 模型结果可比较，但没有已确认合成支持。 |
| C | 工具缺失、警告、域外、元数据/规则冲突，或已确认规则/失败案例提示风险。 |
| D | 结构输入未通过基础检查，预测不执行。 |

同级先按问题数量。同分组全部候选均有同一模型、同图策略且可用于排序的域内 P/U 参考时才用该分数，否则全组改用同一图策略/模型的 CLscore；仍不可比则不按合成分数排序。热结果也须同一模型且域内，全部有区间时比较下界，否则全组使用点预测，最后按输入 ID。JSON 的 priority.ranking_basis 记录实际采用的依据，不把两个尺度直接混比。给定温度目标后，未达到目标或区间下界不足会被标记。规则是透明的默认实验核查优先级政策，并非经过专家标注验证的合成分级标准。

现用 PU-CGCNN 权重已核对为原作者无机晶体模型，在 MOF 上的预测有效性未验证；因此当前默认运行带跨领域警告，样例均为 C。A/B 是政策可表达的状态，不代表现有模型已经满足相应适用性要求。

相似温度案例使用训练描述符的标准化距离，保留主要差异字段。合成案例可按金属、配体、拓扑和文件哈希检索。匹配的已确认规则可以提供合成支持。对同一 CIF 的已审阅成功案例，未填写条件时，报告明确标为历史依据。填写了条件时，只有全部所填字段与案例相符，才计入已确认合成支持。字段不同或无法对照的案例继续展示，报告会提示核查。未填写的条件仍需核实。同一 CIF 的成功与失败记录也会保留。

## 维护案例与规则

默认种子在 `knowledge/`，包含作者训练案例、实测条件以及未确认的文献案例/规则草案。本机 SQLite 由首次运行初始化。共享源通过 JSONL/PR 维护；已有库不会被种子覆盖，也不会自动恢复已归档条目。

```bash
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite search --kind rule
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite get --id literature.activation-separate
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite put \
  --file /path/to/updated-record.json --actor operator-name --expected-revision 1
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite history --id literature.activation-separate
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite archive \
  --id literature.activation-separate --actor operator-name --expected-revision 2
.venv/bin/python -m mof_agent knowledge --db outputs/knowledge.sqlite export --output outputs/knowledge-export-new.jsonl
```

新增条目不传 expected revision；更新已有条目必须使用当前版本。`import --file FILE --actor NAME` 原子导入新的 JSONL，重复或不合格条目会使整个导入回滚。归档只设置 inactive，历史和记录仍可用 `get --include-archived` 读取，随后可按当前版本恢复。

修改已审阅案例或规则时，若提交仍沿用旧审阅人和审阅时间，内容变更会把新版本存为草案，命令返回 `review_reset: true`。旧批准记录可以在 `history` 查看。新版本可由审阅人填写新的审阅信息后重新批准。单纯归档或恢复保留原审阅状态。

批量评估在检索和规则计算前读取一次当前有效知识记录。整批使用同一个版本，期间写入的更新在后续评估中读取。报告和 JSON 保存有效记录数和版本摘要，具体引用仍保留条目版本和摘要。

每条证据需要 id、kind（case/rule）、title、text 和 source.type/reference，可选普通 HTTP(S) 来源 URL。规则需 topic、judgment（supported/risk）和条件数组；条件只访问 `metadata`、`structure`、`synth`、`thermal` 的字典字段，不执行代码。支持 eq/ne/lt/lte/gt/gte/contains/exists。缺失或不匹配类型产生 unknown；未确认规则为 draft，不驱动排序。

专家确认是显式的 `expert_review.status=approved`，同时需要 reviewer 和 reviewed_at；系统记录操作者声明，不认证专家身份。建议保留审阅依据和实验条件，避免把模型意见录为专家事实。恢复归档、修改出处和改变专家状态都会形成新的版本和审计记录。

## 嵌入其他 Agent

可直接调用 `mof_agent.assessment.assess_candidates()`，或把 `tools/mof_assess.json` 作为 function tool 的定义，并把参数分派到该函数。项目 Skill 位于 `.agents/skills/mof-assess/SKILL.md`；按所用 Agent 的技能加载方式使用，不依赖本机用户目录。此工具负责候选评估，不负责从目标性能生成新 MOF。

## 可选 MOFChecker

配置参见[安装说明](安装.md)。启用结构worker后，JSON新增 structure_checks、structure-quality 引用和 failed_tools；选择的11项逐项记录。结构worker失败会partial，完成的数值模型结果仍保留。旧配置省略该节则保持禁用。


每次新评估会在输出的 program_source/mof_agent 保存本项目 worker 源码快照；worker 从副本执行，program_sha256 对应该次启动前的文件。长任务期间编辑项目不会改变已捕获 worker，模型资源仍需保持哈希一致。

候选metadata还可填写显式单位的 `synthesis_conditions`，按条件差异找同材料案例；报告展示未知/不可比较项。库存溶液只有浓度明确且相同时才比较体积。五条展示上限不会隐藏同CIF的不同结果/审阅状态。
