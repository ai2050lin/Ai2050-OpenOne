# P4353 PREREG v1 — 幅度-kd Kruskal-Wallis

## 查重
P4350/P4351 均为符号（sign）离散 MI；|v| 连续幅度与 kd 的关系无先例。无重复。

## 冻结输入
同 P4350/P4351：`p4338_gen_rule2/states_{model}_step{si}.npz`、U_src（P19.source_subspaces）、U_F3（P4322）双基并行。

## 假设
若 delta 幅度（|v_ij|）携带 kd 信息（符号离散化之外的连续通道），则 kd 三组的 |v| 分布应有差异。

## 指标与门
- Kruskal-Wallis H（kd 三组 |v_ij|），perm p（行内置换 kd，n=1000）
- 效应量 epsilon²=(H-n+1)/(n-1)
- 内标：step0 任一轴任一基 p<0.05 必须 PASS，否则 INSTRUMENT_FAIL
- 报告：双基 × 3 轴 × 5 步全表（report 含逐步全表，纪律缺口教训）

## 判决树
- step0 内标 PASS 且 step1-4 ≥2 步显著（主基任一轴）→ **AMPLITUDE_CARRIES_KD**
- 内标 PASS 但 step1-4 不显著 → **AMPLITUDE_NOT_CARRIER**（符号是唯一通道）
- 内标 FAIL → INSTRUMENT_FAIL

## 严格审视预登记
1. |v| 与总剂量 ds 强相关（ds=‖D@U_src.T‖₂ 与轴分量幅度共享总能量）——ds 对 kd 的 KW 平行报告作混杂对照；若 ds 也显著则幅度-kd 可能是剂量-kd 的影子。
2. epsilon²<0.02 的显著结果记为「显著但微弱」，不进入载体记账。
3. perm 为行内置换，同 P4350 局限。

## 预算
零 GPU，<5 min/模型。
