# 与作者特征表对应的结构样例

这三份 CIF 原样取自 [CoRE MOF 2019 v1.1.2 的公开 ASR 数据](https://zenodo.org/records/3528250)，用于检查升级后的特征生成与作者已发表特征是否一致。数据采用 CC BY 4.0；完整作者、来源、档案及文件哈希见 `provenance.json`。使用时请保留这些署名和来源。

选择依据是与 MOFSimplify 温度特征表存在相同 CoRE ID，未根据模型误差挑选。`ABEXIQ_clean` 属于作者训练集，另两份属于作者测试集；只用于固定模型之后的描述符一致性检查，不用于模型选择、阈值调整或检索训练库扩充。

## 固定模型重建参考（2026-11-15）

`thermal_rebuild_protocol.json`固定已有CatBoost模型的1425棵已选树、参数、训练CSV哈希及0.001°C数值门槛。`thermal_rebuild_training_reference.json`仅为原模型在2005条原训练向量上的输出，不含验证/测试标签，也不用于重新选择模型。`thermal_fusion_reference.json`记录原Mac部署在五份固定特征向量上的ANN/树模型/融合输出；这些向量沿用既有描述符参考，只检查部署实现，不作为新的泛化评测。

训练数据来源为Nandy等的[MOFSimplify公开数据](https://doi.org/10.5281/zenodo.5737968)，CC-BY-4.0；原模型与选择记录见`reports/2026-11-09/thermal-improved/metadata.json`和 [温度评测](../../reports/2026-11-09/thermal-benchmark/test_metrics.json)。重建参考是本项目从既有模型计算的派生输出，不是新的实测温度。已有作者验证分区早停及经验区间的独立性限制继续保留。
