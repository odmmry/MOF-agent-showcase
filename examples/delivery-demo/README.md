# 三候选演示：已报道来源、假设来源和坏输入

这是功能演示，使用仓库中已经曝光的QMOF v18 DFT回归样例，不是新的独立准确率测试。P/U是数据库来源标签，假设来源不等于实验失败；坏输入是人为缺失晶胞和位点的文件。CIF许可与署名见`data/pu_stable_smoke/README.md`及`data/models/pu_stable_v1/ATTRIBUTION.json`。

从 `main` 获取代码，再按 [环境恢复](../../docs/安装.md) 准备科学环境与模型。下面命令从项目根目录执行，输出目录使用未占用的新名字。

```bash
.venv/bin/python -m mof_agent init --project-root . \
  --output outputs/demo-new.local.json --offline \
  --synth-runtime outputs/synth-runtime \
  --thermal-runtime outputs/thermal-runtime \
  --thermal-enhancement outputs/thermal-enhancement-restored \
  --pu-reference data/models/pu_stable_v1
.venv/bin/python -m mof_agent doctor --config outputs/demo-new.local.json \
  --no-llm --output outputs/demo-new-doctor.json
```

融合模型需按[恢复步骤](../../docs/固定热融合模型恢复.md)准备。Linux 的采样策略需与实际运行环境一致。

```bash
mof_demo_exit=0
.venv/bin/python -m mof_agent assess \
  --input data/pu_stable_smoke/qmof-0001b0d.cif \
    data/pu_stable_smoke/qmof-14064a5.cif examples/delivery-demo/invalid.cif \
  --metadata examples/delivery-demo/metadata.json \
  --config outputs/demo-new.local.json --output outputs/demo-new --no-llm \
  > outputs/demo-new-execution.txt 2>&1 || mof_demo_exit=$?
test "$mof_demo_exit" -eq 2
.venv/bin/python scripts/check_agent_smoke.py \
  --assessment outputs/demo-new/assessment.json \
  --enhancement outputs/thermal-enhancement-restored --random-policy platform-native \
  --expected-candidates 3 --expected-invalid 1 > outputs/demo-new-check.txt
```

包含坏输入时，CLI预期退出2、批次`partial`，但两个有效候选仍应完成双任务，坏输入D级且无分数/温度。最后的核查脚本应退出0；它还验证真实148特征、融合模型身份、完整源码捕获、检索与排序依据。Linux的`--random-policy`应与其实际配置相同。

查看`outputs/demo-new/report.md`与`assessment.json`。需要在线解释时，可对已保存事实运行下面命令，不重复科学计算；密钥只用环境变量，重放与离线原报告分别保留。

```bash
.venv/bin/python scripts/audit_evidence_disclosures.py \
  --assessment outputs/demo-new/assessment.json \
  --output outputs/demo-new-live-explanations --live --response-format text
```

如需比较来源分数，可在 init 命令中保留稳定图参考并追加 `--distance-diagnostic`。详见[评估方法](../../docs/评估方法.md)。
