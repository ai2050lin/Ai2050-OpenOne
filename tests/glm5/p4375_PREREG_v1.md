# P4375 PREREG v1 — rand 逐方向预测准确率的几何分解（2026-12-16 22:45 冻结）

## 1. 背景

P4372 判 MIXED_COORD_PARTIAL：坐标+原型规则对 rand 塌缩类的逐方向
预测准确率呈双峰（qwen 0.000-0.987、gemma 0.174-0.681）。本相位
（探索性登记，零 GPU）分解：**哪些方向几何特征预测「规则可用性」**。

## 2. 材料（冻结）

P4372 report 的 per_dir_acc（qwen 32、gemma 32 方向-步实例）；
方向重建=P4370/P4372 同构（seed 43700+si*100+k，Q[0] 归一）。

## 3. 特征（每方向 u，先冻结后跑）

1. axproj_k = |u·U_src_k|，k=0,1,2（三轴投影幅）。
2. axproj_max = max_k axproj_k；axproj_sum = Σ axproj_k。
3. pair_cos_max = max over 3 条无向 pair 轴 |cos(u, û_pair)|
   （P4372 pair_axes 口径）。
4. u_inplane = ||U_src^T (U_src u)||（u 在 U_src 张成子空间内的
   能量占比）。
5. dose_dir = u·(D̄_Usrc)（方向与步均值 U_src 投影方向的 cos；
   D̄=该步全部行 U_src 投影均值）。

## 4. 门（Spearman ρ(per_dir_acc, feature)，n=32）

- **G_GEO**：任一特征 |ρ| ≥ 0.35（n=32 双侧 p<0.05）→ 登记为
  「规则可用性的几何预测子」候选；否则 → NO_GEO_PREDICTOR
  （规则可用性与本特征族无关，双峰残差保持开放）。
- 附记：逐特征 ρ 表+散点数据落盘 report；不做事后门修正，
  最高 |ρ| 特征标注为探索性。

## 5. 判决映射

- GEO_PREDICTOR_{model}：G_GEO 过。
- NO_GEO_PREDICTOR_BOTH：双模型全特征 |ρ|<0.35。
- MIXED：单模型过。

## 6. 纪律

- 零 GPU；特征定义先冻结；n=32 小样本所有结论标注探索性，
  不得进入律 2 正文（仅开放问题区引用）。
