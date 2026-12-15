# MIL-53(Fe) 对称 CIF 测试样例

来自 Çiftçi, Esengül; Ortín-Rubio, Borja; Tokuda, Shun; Heck, Fabian; Stemmler, Friedrich; Küster, Kathrin; Canossa, Stefano; van Slageren, Joris; Lotsch, Bettina V.; Krause, Simon（2026）公开的 Fe–BDC 结构数据，DaRUS V1，CC BY 4.0。文件 `MIL53Fe_x1_RT_ref_twin2_hklf4.cif` 的编号为 490572。[数据集](https://doi.org/10.18419/DARUS-5802) · [原文件](https://darus.uni-stuttgart.de/api/access/datafile/490572) · [许可](https://creativecommons.org/licenses/by/4.0/)

仓库样例只截取数据块名、化学式、空间群和显式对称操作、晶胞参数以及原始原子位点表。省略了衍射和精修记录，换行统一为 LF。原文件和样例分别用同版本 pymatgen 解析，晶胞、分数坐标和 72 个有序位点逐项一致。molSimplify 位点读取器对两份文件都读到 10 个相同的不对称位点。

- 原公开文件 SHA-256 `abd90ec90c9cc68f2fc4d3e8b28329d85a2c8bd3d2425c4e204df420c6e80349`
- 简化样例 SHA-256 `5fa194909d7d99fb900878290017c86b2652009de17265f644975f0ec853f00a`

CI 用该样例和同一完整晶胞的 P1 表示比较。第一份用于验证自动回退，第二份用于验证无回退的热结果。只有第一份填写材料和条件，检查是否仅在明确材料范围内检索到铁基案例。对照条件来自独立的 Fe–BDC 案例数据集，样例不绑定原合成实验，不用于评估模型准确率。
