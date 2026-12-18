# P4330 PREREG v1 — U_F3 供体衰减量化（2026-12-16 16:45 冻结）

## 1. 科学问题

P4327：U_F3（疑问帧类子空间）作供体注入 5 新帧，H2（`算{cls}的是{e}`，类词中置）
最弱（qwen 0.166 / gemma 0.363）。**衰减由什么承载**：剂量不足 / 轴替换 / 对齐几何 /
未解释？

## 2. 数据（全部冻结在盘，零重采）

- `p4327_blind5/states_{mdl}.npz`：Hr_/Hd_ × 5 帧（各 156 行，末层）。
- `p4327_blind5/raw_{mdl}.npz`：mg_base / mg_src / mg_f3 / mg_rand / mg_self_H1..H5。
- U_f3：`p4322_f3_subspace/raw_{mdl}.npz['U_F3']`；U_src：`P19.source_subspaces`。

## 3. 分析

### A 逐行分解（零 GPU）

每帧 F（valid 行）：flip_row(f3) 与下列量的关联——
- dose_r = ||D_r @ U_f3.T||（逐行投影范数）
- align_r = 每轴 cos(Δ_r, u_i)（i=1..3）+ 行 delta 在 U_f3 内能量占比
- base margin（kd vs ks logit 差）
报告逐帧均值/分布 + flip/不翻两组的点二列相关。

### B 剂量匹配臂（GPU 小，判决性）

**f3_dm**：投影后按行缩放，使 dose == H1（最强帧）median dose；其余同 P4327 patch 口径。
臂集：{f3, f3_dm, u1, u2, u3, u1u2, u1u3, u2u3} × 5 帧；flip 口径逐字 P4327
（argmax==kd，valid=base argmax==ks）。

## 4. 判决门（预注册）

- **主门 G_DOSE**：H2 的 f3_dm flip ≥ 0.50 → **DECAY_DOSE**（幅度衰减主因，
  几何未换）。
- 未过 → 查逐轴表：若 H2 单轴/双轴 flip ≥ 0.8×full → **DECAY_AXIS**（轴替换
  型衰减，三维联合非必要）；否则 **DECAY_GEOM**（剂量与轴均不解释）。
- 附带（非门）：H3/H4/H5 的 f3_dm 对照；per-axis 全表；dose 与 flip 点二列
  相关系数表。

## 5. 边界登记

- 读出=logit 域 3 类词 argmax（P4327 口径）；valid 分母沿用 base。
- U_f3 为 F3 帧内估计（P4322 冻结），H1-H5 为新帧——衰减定义限定该供体。
- GPU 预算 < 5 min/模型（仅 lm_head 级臂 + 引擎装载），串行排在 P4329 后。
