# P6p 预注册：早窗计算增益差异定位（bare / 孤立前向 / 问题框架 / 完整上下文）

## Phase 3924 · 背景与动机
- P6o（3923）：bare→L2 上下文的实体类几何增益 A（P6c 词表，θ 显著族）=+0.058、
  B（P6h 词表）=+0.009——显著族在早窗获得更大计算增益；词表效应在计算期非 bare 嵌入。
- 待解：这个增益由什么计算产生？候选：①词内计算（实体词自身 token 间 attention+FFN）；
  ②问题框架交互（「X 是一种{cat}吗」中实体与 cat 词的 attention）；③fewshot 前文交互。

## 设计（三方前向对照 + 冻结值）
- 每 cell（A/B 词表）：
  1. BARE：embed lookup（P6o 冻结数字，A=0.3200/B=0.3680）；
  2. ISO0：孤立前向 prompt=实体词本身（无上下文）——L0..L6 实体 span（全部 token）mean
     → r_iso0(L2)（64 行）；
  3. ISOQ：prompt=「{entity}是一种{cat}吗？答：」× 4 probe（无 fewshot，1088 行/词表）
     ——L2 实体 span mean → r_isoq(L2)；
  4. FULL：frozen r_scan[L2]（A=0.3783/B=0.3770，P6c/P6h 冻结报告）。
- capture 用 p6h.capture_fixed（全局宽度 pad），层 (0, 2, 4, 6)；r 计算同款 r_between。
- ISO0/ISOQ 行数不同但 r 皆 64 实体 × 16 l1 标签（ISO0 64 行每类 4 行、ISOQ 1088 行每类
  68 行——eta-squared 口径一致可比）。

## 判决门（先固定后跑）
- 分解（每词表）：g_self = r_iso0 − r_bare；g_frame = r_isoq − r_iso0；g_fewshot = r_full − r_isoq。
- 主判据（增益归属，按 A 词表主效应 +0.058 的分解）：
  - SELF-DRIVEN：g_self ≥ 0.04 且 g_self > 2×g_frame → 词内计算承载增益；
  - FRAME-DRIVEN：g_frame ≥ 0.04 且 g_frame > 2×g_self → 问题框架（实体×cat 词交互）承载；
  - FEWSHOT-DRIVEN：g_fewshot ≥ 0.04 且 g_fewshot > 2×max(g_self, g_frame) → fewshot 承载；
  - 否则 MIXED（报告三分量）。
- 词表差异判据（+0.058 vs +0.009 的来源）：报告 A/B 各分量对比；若 A 的最大分量与 B 的
  对应分量差 ≥0.03 → 标注该分量为词表差异主载体（VOCAB-GAIN-AT:{self|frame|fewshot}）。
- FLOOR：ISOQ 无地板门（无答案评分）；capture sanity 门（std>0、范数>5）沿用。

## 意义
- SELF-DRIVEN → 增益=词内自回归计算（多 token 词的组合几何），词表效应=分词结构差异；
- FRAME-DRIVEN → 增益=实体×类词早窗交互（问题框架语义绑定），与综合②「L20-24 语义绑定」
  的早窗版本衔接；
- FEWSHOT-DRIVEN → fewshot 前文交互承载（P6l fewshot 微扰结论的机制化——P6l 显示
  fewshot 交换只 ±0.008，本实验若 FEWSHOT-DRIVEN 则与 P6l 矛盾须重审）。

## 附注
- ISOQ 无 fewshot：prompt 大幅短于 FULL——宽度无越界风险（capture_fixed 全局 pad 兜底）。
- 层取 (0,2,4,6)：L0=第一 block 输出（forward_blocks(0,1)），L2 与 frozen 口径一致。
- r_iso0 口径 caveat：纯实体词前向无「答案位」，LG 无意义，仅取 span 态。
- 复用 p6h.capture_fixed/p6a.entity_mean/r_between/p6o bare 数字（冻结 report）。
