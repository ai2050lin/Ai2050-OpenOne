# P6AH_FULL_CARRIER_PREREG_v1（Phase 3946）

日期：2026-12-11 05:39 ｜ 模型：GLM4-9B ｜ 材料：p6x.true_material（TRUE_L1 FULL 长句，main 64 行/16 类；smoke 16 行）＋ISO 孤立词（方向参照）
脚本：tests/gpt5/p6ah_full_carrier.py ｜ 结果：tests/gpt5/result/p6ah_full_carrier/
机器复用：p6x.forward_cap（span 捕获+ko_map）、p6ad.decompose（公共模）、p6ae.class_contrib（恢复贡献）、p6af 辅助（hh_bins/hh_matched_set/rand_sets/zscore/energy_share）、p6ag（eta2/nc_acc/folds_stratified/load_n8833）。

## 背景（3945 遗留的头号开放问题）
P6af 定案 L4 巨模=单神经元 #8833 载体（ISO 场，top1 能量 96.8%）；P6ag 证明**方向固定、载体随场切换**：FULL 长句场 #8833 几乎关死（HH 0.0017 vs ISO 544）而巨模 norm 仍在（≈429/331，A/B）。FULL 巨模由谁承载未知。

## 预注册问题与判据（跑前冻结）

- **R0 方向与基线健全性**：FULL MD（span-mean）公共模 m_full；|cos(m_full, m_iso)|（P6ad 预期 ≈1）；FULL norm（预期 ~300-450 量级）；#8833 在 FULL 的 HH 均值（预期 ≈0.002 量级，非承载者）。
- **R1 FULL 场能量浓度（诊断）**：一阶分解 C_j = hh_mean_full_j·(m_full·W_down[:,j])，报告 top1/5/16/64/256 能量份额。不设门，作为 R2/R3 的先验排序。
- **R2 KO 阶梯**：KO top-K 能量集 K∈{16,64,256}（按 R1 排序），对照=随机 K 集×3 + HH 分箱幅度匹配 K 集×3。指标：KO 后 FULL MD norm 比值 ratio、方向 dcos（对 m_full_nat 与 m_iso）。
  判决 V_KO：CARRIER-CONCENTRATED（存在 K 使 pos ratio≤0.5 且全部随机臂≥0.9）；PARTIAL-CARRIER（pos < min(rand)−0.1 但不满足前者）；DISPERSED（其余）。
- **R3 单点梯度**：R1 top-16 神经元逐个单点 KO（含 #8833 作为阴性对照臂）。判决 V_SINGLE：SINGLE-CARRIER-EXISTS（min ratio < 0.6，且 #8833 臂 ratio>0.9——验证 P6ag）；NO-SINGLE-CARRIER（全部 >0.8）；混合区 PARTIAL。
- **R4 类几何存活**：对 R2 最强 pos 臂，eta² 与 NC acc（分层折，4096 维 FULL MD）vs 自然基线。判决 V_GEOM：SPARED（|Δeta²|<0.01 且 |Δacc|<0.10——4 行/类，门放宽）；DEPENDENT（否则）。
- **R5 与恢复子网关系**：Jaccard(FULL 能量 top-256, p6ae.class_contrib 在 FULL 材料的 top-256 恢复集) vs 随机对基线。判决 V_OVER：SAME-SET（J/J0≥10）；DISTINCT（≤1/3）；否则 PARTIAL-OVERLAP。

## 替代解释与反例预案
- 若 R2 DISPERSED 且 R3 NO-SINGLE：FULL 巨模=多神经元分布式承载（与压制弥散 P6x 一致），下一步做能量-因果秩相关（R1 排序是否预测单点 KO 效应）。
- 若 KO 后方向转向 m_iso 而非保持：说明 FULL 巨模含 ISO 不可见的第二成分，公共模分解复核（P6af 的 cm 指标）。
- HH span-mean 与 MD span-mean 的可加性在此为近似（跨位置均值），R1 只作排序先验不作判决。

## 通过条件
A/B 双词表判决一致；smoke 仅验链路。fail→如实记 DISPERSED/反例，不追门。


### 前提修正注记（smoke 后、main 前，2026-12-11 05:43，非数据驱动改门）
- 3945 MEMO 判读文本「#8833 关死而巨模仍在（norm 429/331 vs ISO 0.67）」把 ISO/FULL 写反：P6ad 原始锚点=ISO 巨模 429/331、FULL 同层仅 0.67（~600× 坍缩）。巨模是 ISO 现象，FULL 无 429 巨模可追。
- smoke R0 实证（vocab A，16 行）：FULL MD norm=0.66、与 ISO 巨模方向 |cos|=0.06——复证 P6ad 坍缩。
- 本 Phase 重新定位为两问：①FULL 小 delta（0.67）的承载结构——能量 top-K KO 阶梯是否部分坍缩（smoke 已见 pos64 ratio=0.886/dcos=0.819 的 PARTIAL 信号）+单点梯度；②FULL 场 HH 能量 top-256 与 P6ae 恢复子网 top-256 是否同一集合（smoke J/J0≈15× SAME-SET 信号）。
- R4 门不变（main 64 行=4 行/类，eta² 非平凡；smoke 1 行/类 eta²=1.0/acc=nan 为已知病理，不作数）。R0 期望值改记 norm≈0.6-0.7、cos_iso≈0（若 main 显著偏离再议）。
