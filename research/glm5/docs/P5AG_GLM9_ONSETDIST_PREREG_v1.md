# PREREG — ARITH_COLOUR_P5AG_GLM9_ONSETDIST_v1 (Phase 3894)

## 目标命题（E2，可证伪）
P5ad 判 STEP-SUBSET-EXPANSION（检索域翻转=吸收态、子集扩张），并提出
可检验推论：两域宏观运动学差异（算术 GRADUAL vs 检索 STEP）可能来自
逐样本开启窗分布的形状而非机制本质。本 phase 在两域分别测逐样本
flip 向量，定义每样本开启窗 onset = 首个 flip=1 的窗（未开启=∞），
比较两域 onset 分布形状。
- H-NARROW：检索域 onset 分布显著更窄（STEP 外观来自样本开启时间
  集中）。
- H-SIMILAR：两域分布形状（span 归一化标准差）同构，宏观差异来自
  分布位置与窗采样粒度，机制开启运动学跨域同构。

## 材料 / 协议（逐位沿既有 phase）
- 算术域：P5G.gen_add_fewshot(n=200, seed=38671)，窗 (26,28,29,30,31,32)，
  ones-subspace 投影 patch（P5y 口径，colour_space(units)，alpha=1.0）。
- 检索域：P5H.gen_twoobj(n=200, seed=38681)，窗 (24,26,28,29,30,31,32)，
  colour_space(ci) 投影 patch（P5ac/P5ad 口径，alpha=1.0）。
- 每窗保存逐样本 flip（0/1）与逐窗 cap/margin。

## 冻结统计量与门
- G1 复现锚：
  a) 检索域 L31/L32 逐样本 flip 向量与 P5ad report.json 存档逐位一致；
  b) 算术域 L32 macro flip ∈ 0.550±0.15；两域 floor≥0.8。
  违反 -> REPLICATION-DRIFT。
- G2 churn 量：err = max_w [P(onset≤w) − flip_w] ≥ 0.05 -> 如实报告
  CHURN 分量（P5ad 只测了单窗对，本 phase 测全程回撤）。
- G3 形状（只计已开启样本，分别报告开启率）：
  σ_norm = std(onset) / (w_max − w_min)，域内计算；
  SPREAD-RATIO = σ_norm(retrieval) / σ_norm(arith)。
  ratio <= 0.6 -> ONSET-NARROW-SUBSET（H-NARROW 成立：检索域开启
  时间更集中，宏观 STEP=窄分布投影）；
  ratio >= 0.85 -> ONSET-SHAPE-SIMILAR（H-SIMILAR 成立）；
  否则 -> ONSET-SHAPE-MIXED。
- onset 直方图与 CDF 重构随判决落盘（描述性，不另设门）。

## 已知硬伤（预注册）
- 两域窗集不同（检索域含 L24/26，算术域自 L26 起）——span 归一化
  缓解但不消除窗粒度差异；算术域 L27 缺测（沿 P5y）。
- onset 定义含 churn 敏感性：早期假阳性翻转会把 onset 提前；
  G2 单独报告 churn 使判读可分离。
- 单 seed 单材料/域；patch 剂量 alpha=1.0 沿用（剂量-响应未在本
  设计内扫描）。
