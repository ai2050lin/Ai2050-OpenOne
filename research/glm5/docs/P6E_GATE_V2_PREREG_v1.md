# P6e（3909）预注册：树门修订 v2（θ 主判据 + 跨组抑制次级判据）与 P6c 离线重判

## 查重回执
P6c（3907）冻结合取门与 P6d（3908）解剖为唯一直接前置；门修订无先例执行。本轮 = P6c/P6d next 的执行，零前向（native_states.npz + p6d null_arrays.npz 离线复用）。

## 修订依据（透明声明）
- P6d 证实：|cos| 型 diff 统计量 within 侧被组合学基线完全占据（obs 贴零分布中位数，p=0.267）、cross 侧被 16 维有效子空间伪影抬高（obs 反而低于全域零分布）。diff margin 门的「边缘性」为伪影之差。
- **本修订为事后修订（post-hoc）**：由 P6d 统计效度诊断驱动（|cos| 口径错误的具体机制已定位），非挑选性翻转；但翻转结果（TREE-NULL→TREE-ROBUST）属暂定判决，须后续独立材料/seed 复现方可升格。

## 新门定义（v2，先固定后重判）
- **TREE-ROBUST(v2) ⟺ θ_obs ≥ θ_null95 + 5° 且 p_θ = P(null_θ ≥ θ_obs) < 0.01**（diff 合取项删除）。
- 次级判据（入判决串、不设门）：**CROSS-SUPPRESSED ⟺ obs_cross < null_cross 的第 5 百分位**。
- PLANES-DISTINCT / EARLY-CARRIER 沿用 P6c 冻结结果（3907 report.json），不重算。
- **Seed 稳健性**：置换零分布双 seed 重生成（39081 复用 + 39091 全新），两 seed 下 θ 门与 cross 判据同向 → 判决 seed-robust；异向 → SEED-FRAGILE。
- 综合升级规则：TREE-ROBUST(v2)+PLANES-DISTINCT+EARLY-CARRIER-CONTENT → 综合第⑧条升「层级子空间分解=正式候选（v2 门下定案，待独立材料复现）」。

## 重判材料
- C0/g_of_l1/Dtrue/Dwrong：p6c native_states.npz；θ/cross 零分布：p6d null_arrays.npz（seed 39081）+ 全新 39091 重生成（同一冻结机器 parent_axis_and_within_g + min_principal_angle + sib_vectors 全对比对口径）。
- 观测值统一 P6d 口径：θ_obs=69.55（P6c 69.52 为同机器不同 rng 流，取 P6d 复算值为准）、cross_obs=0.0438、within_obs=0.4289。

## 边界
- 单层（l*=38）、单材料、单模型不变；重判仅改门不改数据。
