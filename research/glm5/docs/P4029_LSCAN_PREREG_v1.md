# P4029 预注册：帧间映射复用率全层扫描

**日期**：2026-12-12 10:44（取号 4029）。数据：P4024 冻结 states（40 层全量）。零 GPU。继承 P4028 v2 方法（in-sample Procrustes + leave-frame-out 复用），唯一新变量 = 层。

## 1. 问题

4028 在 L34 判 MAP_PERFRAME_APPROX（拟合 0.956 / 复用 0.385）。映射拟合优度与复用率的**深度剖面**是什么：复用率是否在类几何崩解带（若存在，参照 4021 gemma；GLM 无中段谷）或浅层/深层有结构变化？

## 2. 分析定义

对每层 L∈[0,39]：每帧类算子（单位化）→ in-sample Procrustes fit(Q0→COMM) 与 leave-frame-out reuse（R*(Q0→COMM) 预测 FILL/NEUT/ASRT 中位 μ_cos）。曲线两条：fit_L、reuse_L。幅度比曲线（帧收缩深度剖面）同时报出。

## 3. 冻结判决门

- **G-S1（复用率结构性）**：reuse_L 曲线的极差 ≥ 0.3（存在结构化深度依赖）→ PASS（记剖面位置）；< 0.3 → FLAT（复用率全程均匀低）。
- **G-S2（深部最优）**：argmax(reuse_L) 位于深层（归一化深度 ≥ 0.6）→ PASS。
- descriptive：fit_L 曲线、gram_dev_L、幅度比_L。
- 判决：S1∧S2 → **REUSE_DEEP_STRUCTURED**；S1∧¬S2 → REUSE_SHALLOW_STRUCTURED；¬S1 → REUSE_FLAT。

## 4. 预测（冻结）

Δ 幅度沿深度单调建立（4026）；类算子结构深层最强，预测 fit_L 与 reuse_L 双双随深度上升，argmax 在 L30+；G-S1 PASS（浅层类算子幅度低、结构弱）。

## 5. 失败动作

曲线数值异常（μ_cos>1 或 NaN>2 层）→ 排查装载；其余照实记录。

## 6. 边界

同 4028（组级映射、12 类、幅度分离）；浅层复用率受幅度伪影影响（方向未定区），解读带限定。
