# P4310 PREREG v1 — 终止符行对照臂（P4307 混杂③排除，零 GPU）

冻结时间: 2026-12-16 12:38 (CST)
输入（冻结在盘）: P4307 report_main.json（全层 cos 曲线）+ 三模型
vectors.npz（mains_k）；P4307 rand q95 复用。

## 1. 问题

P4307 局限③：类词槽主效应与类词行正交，可能因为主效应部分用于
「句尾下一 token 准备」（终止符/句号）而该行未被对照。本相把终止符行
补进对照，判定 k 槽主效应的功能归属三分支。

## 2. 对象与参考（冻结）

- 参考行（每模型两臂）：句号 '。' token 行（glm 1773/qwen 1773/
  gemma 236924，已核实单 token）+ eos token 行（glm 151329/
  qwen 151645/gemma 106，模型专用终止符）。
- mains_k[L, w]，w∈{水果,动物,家电}；per-layer cos（f64）；主读数=
  late 带中位（glm/qwen L30-39，gemma L24-33，与 P4307 一致）。
- rand q95 沿用 P4307（同 seed 4307 冻结值，从 report 读）。

## 3. 判定分支（冻结）

逐词：term_cos = max(句号臂, eos 臂) 的 late 中位；cls_cos = P4307
late 中位（mean 行口径）。
- CONFOUND：term_cos ≥ 0.3 且 term_cos − cls_cos > 0.1 → k 槽主效应
  主要是下一 token 准备，P4307 DIVERGED 解读降级为「写入不直接对类词
  行，主要功能=终止准备」。
- WRITING_DISTINCT：term_cos < 0.3 且 cls_cos < 0.3（P4307 全 DIVERGED
  维持）→ k 槽主效应既非类词读出亦非终止准备，功能归属开放
  （第三种：句法框架/语义账本保持）。
- BOTH_HIGH：term_cos ≥ 0.3 且 cls_cos ≥ 0.3 → 双功能复合。
逐模型多数词定模型标签，三模型联合：≥2 模型 CONFOUND →
KDIR_NEXTTOKEN_CONFOUND；≥2 模型 WRITING_DISTINCT →
KDIR_WRITING_DISTINCT；否则 KDIR_SPLIT。

## 4. 限制（预登记）

- cos 低不证明「无终止准备」——主效应可能混合多功能子空间，cos 只测
  单行方向占比；本相只排除/确认「终止符主导」这一个候选解释。
- eos 行在训练中语义稀疏（文档边界），方向性弱于句号行——两臂取 max
  缓解。
