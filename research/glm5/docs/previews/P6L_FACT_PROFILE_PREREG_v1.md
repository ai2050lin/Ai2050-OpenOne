# P6l 预注册：晚窗 r 剖面材料依赖 2×2 析因（词表 × fewshot）

## Phase 3919 · 背景与动机
- P6c（3907）材料 r_scan 从 L2=0.378 爬升至 L38=0.511（晚窗峰，l*=38）；
- P6h（3914）独立词表同协议 r_scan 在 L18 达峰 0.468 后缓降（L38=0.456），无晚窗峰。
- 两材料结构完全同构（4 组×4 类×4 实体，同一 prompt 模板与 fewshot 格式），差异仅在
  ①词表实体名 ②fewshot 内容句。θ 同为材料依赖（P6h 失败）。本实验把「材料依赖」定位到具体成分。

## 设计（2×2 析因，cell A/B 复用冻结报告不重跑）
- A = P6c 词表 + P6c fewshot（已有，3907 冻结 r_scan）
- B = P6h 词表 + P6h fewshot（已有，3914 冻结 r_scan）
- C = P6h 词表 + P6c fewshot（新跑）
- D = P6c 词表 + P6h fewshot（新跑）
- 每 cell：P6c/P6h 冻结协议 capture_fixed（CHECK_LAYERS=range(2,40,2) 全 19 层）
  → floor（FLOOR_GATE=0.85，不过即 FLOOR-WEAK 终止）→ entity_mean → r_between 剖面。
- 无 patch/θ/plane 臂——本 phase 只回答剖面归属。

## 判决门（先固定后跑）
- 晚窗标量 late(cell) = mean(r_scan[L], L∈{28,…,38})；全剖面距离
  d(X,Y)=mean_L |r_X[L]−r_Y[L]|。
- 主效应（2×2，cell 编码 A=y_cc, B=y_hh, C=y_hc, D=y_ch；第一下标词表、第二下标 fewshot）：
  eff_vocab = |(late_A+late_D)/2 − (late_B+late_C)/2|；
  eff_fewshot = |(late_A+late_C)/2 − (late_B+late_D)/2|；
  interaction = |late_A + late_B − late_C − late_D| / 2。
  （v2 修订：v1 误写 interaction=|A−B−C+D|/2，与 eff_vocab 恒等，VOCAB-DRIVEN 分支不可达——判决前修正，freeze2 落实，main 重跑。）
- 判决树：
  1. 任一新 cell floor min < 0.85 → FLOOR-WEAK（记录 cell）；
  2. max(eff_vocab, eff_fewshot, interaction) < 0.02 → LATE-NULL（两成分均不解释晚窗差异，差异源在 A/B 报告的其它协议差，需回查）；
  3. eff_vocab ≥ 0.02 且 eff_vocab > 2×max(eff_fewshot, interaction) → VOCAB-DRIVEN；
  4. eff_fewshot ≥ 0.02 且 eff_fewshot > 2×max(eff_vocab, interaction) → FEWSHOT-DRIVEN；
  5. interaction ≥ 0.02 且 interaction > 2×max(eff_vocab, eff_fewshot) → INTERACTION-DOMINANT；
  6. 否则 MIXED（报告三效应值）。
- 次级（剖面级，不作判决）：d_vocab=(d(A,D)+d(B,C))/2 vs d_fewshot=(d(A,C)+d(B,D))/2，
  与标量判决的一致性检查。

## 意义
- VOCAB-DRIVEN → 实体名嵌入几何决定晚窗 r 走向——与 θ 材料依赖同根源假说合并检验（次级对照：P6c 词表 cell 的 θ 亦应恢复显著趋势，但本 phase 不算 θ，留待后续验证）。
- FEWSHOT-DRIVEN → fewshot 句内 cat 词位污染早-晚窗 ent 剖面（fewshot 实体/类与词表重叠度：P6c fewshot 的 香蕉/水果/沙发/家具 与词表部分重叠；P6h fewshot 章鱼/台灯 在词表外——重叠度本身是候选机制）。
- 无论何种结果，l* 与 θ 的「材料敏感量」标签都获得机制级归因或排除。

## 附注
- fewshot 交换后行宽分布变化：P6c fewshot 4 行 vs P6h fewshot 4 行同长度格式；capture_fixed
  全局宽度 pad（P6h 修复版），无越界风险。
- 复用：p6c.GROUPS/p6c.FEWSHOT/p6h.GROUPS/p6h.FEWSHOT + p6h.capture_fixed/spans_of
  + p6a.entity_mean/r_between，全部 import 不复制。
