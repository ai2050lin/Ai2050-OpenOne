# P4344 PREREG v1 — 残差 gap 几何定位（2026-12-16 21:14 冻结）

## 0. 查重

受信中心查询：把 P4342 的行为级「部分几何偏移」落到逐行几何量的分析
为本项目首次登记，无同类测试。全部材料已冻结（P4338 states、P4340 raw
flips、P4342 base logits/edges、U_src/U_F3），**零 GPU**（纯 numpy 分析），
直接运行。

## 1. 问题

P4342 判决的第三因子（同边际真实效能损失，beta_is_late −0.20/−0.48）
是行为级推断。本相位检验：匹配剂量下的逐行 flip 是否与逐行几何量
（delta 在 U_src 上的投影占比）相关——若相关，效能损失定位到「delta
方向偏离 U_src 行空间」的行级几何；若不相关，效能损失在读出侧或
非方向因素，理论需改写。

## 2. 材料（冻结复用，零重采）

- P4338 states_{model}_step{si}.npz（Hr/Hd，行序=P4319 F1 断言）。
- P4340 raw_{model}.npz：`{si}:src_dm_c{c}` per-sentence flips、ks/kd。
- P4342 base_{model}_step{si}.npz（逐行类词 logits，位级锚已过 dev≤0.0005）
  与 report edges（margin 四分位层界）。
- U_src=P19.source_subspaces(model, last)；U_F3 同源。
- 冻结复现锚：由 raw flips 重算的 flip_src_dm_c1 聚合值 vs P4340 report
  逐步值，dev<0.01。

## 3. 设计

1. **逐行投影占比** s_i=||D_i@U_src.T||/||D_i||（每步每行）；
   t_i=||D_i@U_F3.T||/||D_i|| 同构登记。
2. **子空间级对齐**：late 合并 D 的 top-3 右奇异向量 U_late vs U_src
   的 cross-Gram `U_late@U_src.T`（3×3）奇异值=主余弦（P4329 教训：
   禁用 U.T@U 型公式）；step0 D 的 U_0 同法对照。
3. **行级定位（主检验）**：late 合并 valid 行，flip01@matched(c=1) 对
   s_i 的分层（s_i 三分位）与 Spearman ρ(flip, s_i)；margin 层界内
   二维分层（margin×s_i）做同边际内检验，排除 P4342 已知的 margin
   混杂。
4. **step0 对照**：step0 行内 ρ(flip@natural, s_i) 作参考（U_src 由
   step0 族数据拟合，登记 in-sample 性质）。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-REPRO**：flips 聚合复现 dev<0.01（否则 ANCHOR_FAIL）。
- **主门 ρ_late（margin 层内合并的 ρ(flip@matched, s_i)）**：
  - ρ_late ≥ 0.30 → **GEOMETRY_LOCUS_CONFIRMED**（效能损失行级定位于
    delta 偏离 U_src 的几何，第三因子=方向偏离）
  - ρ_late < 0.10 → **GEOMETRY_LOCUS_ABSENT**（残差非行级几何解释，
    读出侧/非方向因素，理论第三因子改写）
  - 其间 → **PARTIAL_LOCUS**
- **一致性**：margin 层内二维分层的 ρ 方向应与主门一致；t_i（F3 占比）
  同法登记不设门。

## 5. 失败动作

任一冻结文件/键缺失 → 中止不重算；合格 margin 层<2 → SPARSE 登记。
s_i 分布若 step0 与 late 几乎不重叠（重叠系数<0.1），主检验改为
s_i 秩变换后合并，登记。
