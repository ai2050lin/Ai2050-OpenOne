# P4026 预注册：帧旋转层位解剖（零 GPU，复用 P4024 冻结 states）

**日期**：2026-12-12 10:18（取号 4026）。数据：`tests/glm5/result/p4024_eqsuf/states_all_layers.npy`（360 句 × 40 层，FREEZE_v1 冻结）+ 同目录 materials.json。无新前向，纯分析。

## 1. 问题

P4022/4024 确立帧条件化（句尾加 4-token 后缀 → Δ 旋转 ~90° 一步饱和）。帧旋转在**深度轴上从哪一层开始建立**？与 GLM 类几何主干（全程 ≥0.84 无崩解）的空间关系如何？

## 2. 分析定义

对每层 l∈[0,39]：
- Δ_l(e, arm) = ISA−BASE @ layer l, r1=width−2；
- rot_l(arm) = median_e angle(Δ_l(Q0,e), Δ_l(arm,e))；
- cone_l = Q0 帧类内锥角中位（同层）；
- transfer_l = Q0 帧类算子（每类 3 实体 mean Δ）对帧内 Δ 的 μ_cos（同层）；
- 域 gap_l：Q0 帧类算子间夹角（类间中位）− 类内锥（同层）——帧旋转是否伴随域结构同步重建。

**onset 定义**：onset(arm) = 最小 l 使 rot_l(arm) > 2×cone_l（归一化深度 l/39）。对四臂分别计算并取中位。

## 3. 冻结判决门

- **G-R1（late-onset）**：onset 中位 ≥ 0.5 → PASS（帧旋转是深层建立的计算）；< 0.5 → FAIL（浅层即已帧条件化，嵌入/表层效应）。
- **G-R2（结构先行）**：transfer_l 在 onset 前保持 ≥0.8 → PASS（旋转前类结构完好，帧旋转是结构保持的重定向）；否则 FAIL（旋转与类结构建立耦合）。
- descriptive：rot_l 全曲线（四臂）、cone_l、域 gap_l 曲线、4024 L34 端点与本分析复算的一致性校验（absdiff ≤1°）。

## 4. 预测（冻结）

4021 gemma 崩解带在 0.2-0.56 深度；GLM 无崩解。预测 GLM 帧旋转 onset 在深层（≥0.6，L24+ 后），与「读出条件化在深层算子化区建立」一致；G-R2 PASS。

## 5. 失败动作

L34 端点复算与 4024 report 不一致 → 数据装载 bug，排查后重跑；门意外照实记录。

## 6. 边界

GLM 单模型；rot 度量的是 Δ 方向，不含幅度变化；onset 单定义（2× 锥宽阈值）。
