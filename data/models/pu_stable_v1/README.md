# Stable QMOF P/U 数值参考包

该包约1.9 MB，包含本项目固定C=1逻辑回归的数值参数、训练分区适用域引用及验证证明。它不包含原始100个深度模型checkpoint；推理仍需按项目文档准备原始100模型runtime。配置方法见[环境安装](../../../docs/安装.md)。

来源为Andrew Rosen的[QMOF Database v18](https://doi.org/10.6084/m9.figshare.13147324.v18)，数据及派生特征保留[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)署名，详见ATTRIBUTION.json。源档案、输入清单、修改步骤、1811条训练引用及限定范围均记录在包中。没有把作者文献温度或未知合成结果当作本模型标签。

用途仅为QMOF DFT处理域的“已报道/假设来源”参考。U不等于实验失败，分数不是合成成功率；对任意原始/生成CIF，预处理匹配仍无法独立核实。适用域是训练距离启发式，不是置信概率。迁移使用已曝光V2测试做工程审计，没有新的独立测试增益；原始输入V3未过覆盖率门槛的结论保留。

包中migration_protocol/proof记录固定参数和性能门槛，runtime_parity/parity_protocol记录596条数值向量和事前固定21份CIF的部署检查。模型、适用域、骨干资源和归一化方式均绑定校验；只改graph_policy或diagnostic_only不能升级旧模型。归一化仅按物种排序和折回晶胞，不宣称任意位点重排或晶胞表示不变性。
