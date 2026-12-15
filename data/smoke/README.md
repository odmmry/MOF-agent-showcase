# MOF 结构链路样例

来源：[MOFChecker](https://github.com/lamalab-org/mofchecker)，固定提交 `077aa888f78eec374426baefac88378c23503082`。保留仓库 MIT 许可于 `MOFCHECKER_LICENSE.txt`，逐文件 URL 和 SHA-256 见 `provenance.json`。下载日期：2026-11-09。

- `mof-5_cellopt.cif`：上游命名为 MOF-5 的结构样例，文件名提示经过晶胞优化；文件头说明由 pymatgen 生成。
- `zif8.cif`：上游命名为 ZIF-8 的结构样例，文件头说明由 pymatgen 生成。

文件按上游字节原样保存。本项目未核实对应的原始实验测定、结构优化流程、训练集重叠或合成条件；不要把它们称为原始实验 CIF 或独立测试集。此处没有提供真实成功/失败标签，也没有热分解温度真值。运行时生成的 `id_prop.csv` 中 0 只是上游推理接口所需的占位值。
