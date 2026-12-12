# P6m 预注册：交叉 cell C/D 的 θ 门检验（词表是否同时驱动 θ 显著性）

## Phase 3920 · 背景与动机
- P6h（3914）：θ 显著性材料依赖（P6c 69.52 p=0.005 显著 → P6h 词表 61.67 p=0.025 失败，TREE-NONREPLICATED）。
- P6l（3919）：晚窗 r 走向 VOCAB-DRIVEN（eff_vocab=0.0561 ≫ fewshot 0.0079 / inter 0.0012）。
- 假说：θ 依赖与晚窗 r 依赖同根源（词表嵌入几何）。本实验在 P6l 交叉 cell 上直接测 θ。

## 设计
- A/B 沿用冻结 θ 数字：A（P6c 词表）theta=69.52 p=0.00495 显著；B（P6h 词表）theta=61.67 p=0.0246 不显著。
- C = P6h 词表 + P6c fewshot、D = P6c 词表 + P6h fewshot（P6l 材料构造，参数化 build_rows）。
- 每 cell：capture_fixed 19 层 → floor（≥0.85）→ r_scan/lstar（≥0.05 门）→ lstar 层 C0 →
  θ_obs（parent_axis_and_within_g + min_principal_angle，SVD 秩截断口径）+ cross_obs（full_cross）
  → P6e v2 门双 null seed（39142/39143，N=20000，与 P6h 完全相同 seed）：
  TREE ⟺ θ ≥ n95+5° 且 p<0.01（双 seed 合取）；CROSS-SUPPRESSED 次级。
- 次级：组间平面（plane_basis 3 维 + plane_null N=5000 seed 39201）、组内谱 eff_rank。

## 判决（先固定后跑）
- C（P6h 词表）不显著 且 D（P6c 词表）显著 → **VOCAB-CONGRUENT**：θ 与晚窗 r 同根源（词表），θ 材料依赖归因定案；
- D 不显著 且 C 显著 → INCONGRUENT-OTHER（θ 依赖与晚窗 r 依赖不同根源）；
- C/D 均不显著 → C-D-BOTH-NULL（P6c 原词表的显著性还依赖 fewshot 之外的其它成分，词表单独不足）；
- C/D 均显著 → C-D-BOTH-SIG（θ 显著性对材料扰动普遍稳健，P6h 失败归因到 B 特异组合）；
- 任一 cell floor<0.85 → FLOOR-WEAK；lstar r<0.05 → READOUT-ABSENT。

## 意义
- VOCAB-CONGRUENT → 综合⑧的「θ 材料依赖」获得机制归因：词表语义聚类几何；P6c 材料的树几何证据链（θ 轴）限定在特定词表类，跨组抑制/平面/谱/承载四轴仍为稳健证据。
- BOTH-NULL → θ 与词表非充分关系，材料依赖比 P6l 晚窗 r 更细——θ 彻底退出判据集（已降格，本实验为终审）。

## 附注
- θ 口径=P6c/P6h 冻结协议（SVD 秩截断、质心中心化、4 组×4 类、C0 中心化）；
- null seed 与 P6h 一致（39142/39143）保证 B cell 数字可直接对比（P6h 即 B 材料原跑）；
- 复用 p6l.build_rows/ent_spans_of/cat_spans_of（参数化 fewshot）+ p6h.capture_fixed/null_gen_v2/parent_axis_and_within_g + p6b/p6e 几何机器，全 import 不复制。
