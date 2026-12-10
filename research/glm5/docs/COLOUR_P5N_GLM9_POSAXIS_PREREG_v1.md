# COLOUR_P5N_GLM9_POSAXIS_PREREG_v1（v1.1，launch 前修订——3877 审计后前提变更）

**v1.1 修订说明（2026-12-09 15:45，未 launch）**：P5q（3877）证明修正机器下颜色构型子空间在本材料满承载（flip 1.000@L36），原「COL 失败→JOINT 补救」前提失效。COL/JOINT 臂保留为描述性复现锚，判决树改为：E1 位置轴可读性（z 门）+ POS 残差轴因果性。新判决门（按序）：
1. min(floor_F, floor_S) < 0.8 → MATERIAL-WEAK。
2. max_POS ≥ 0.5 → POSITION-AXIS-CAUSAL。
3. zmax ≥ 5 → AXIS-READABLE。
4. 其余 → AXIS-ABSENT。
其余协议（材料、配对、置换零分布、退化窗、捕获自检）不变。

Phase 3875. Freeze: 2026-12-09. E1+E2, GPU (GLM-9B, cuda, 串行于 P5m 之后)。

## 一、动机

P5j（3871）判决 JOINT-ABSENT 后明确转向：「组织方式候选转向句法位置/序列结构编码」。本实验直接检验序列结构候选：承载窗是否按**被询问对象的序数位置**（第一个提及 vs 第二个提及）组织。

## 二、材料（配对设计，名词身份在配对内相消）

统一 rng 流（= P5H.gen_twoobj / P5K.gen_twoobj_n1 的流，seed=38681，二者共享同一抽样序列）：每对抽 n1,n2,c1,c2,c3,s1,s2,t1,t2。

- **F 行（ask-first，逐位=P5k 材料）**：`The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} {s2} {t2} object. Question: What color is the {n1}? Answer:` 答案 c1。
- **S 行（ask-second，逐位=P5h 材料）**：同上下文，问 n2，答案 c2。
- src 行：F 臂 c1→c3、S 臂 c2→c3（各自生成器既有逻辑）。

N=200 对。名词身份在配对差 H_F−H_S 中相消；颜色身份（F 答 c1、S 答 c2）跨对随机均匀，只贡献噪声不贡献偏置，用 cos(d, V_col) 量化。自检断言 F/S 行逐位等于 P5k/P5h 材料且每对 token 数相等。

## 三、E1：配对位置轴可读性

末位捕获 WINDOWS=(20,24,28,32,36,38)，捕获约定 = P3m 协议（block b 之后的状态，forward_blocks(b, b+1) 逐块；**禁用 forward_blocks(b, b)**——range(b,b) 空转，3877 审计确认其静默捕获词元嵌入并使 P5f/g/h/j E2 全部无效）。捕获行加机器自检：跨行 std>0 且范数>5，否则 MACHINERY-FAIL。每窗：配对差 D_i = H_F[i] − H_S[i]，d_w = mean_i D_i，T_obs = ||d_w||。零分布：1000 次随机符号翻转 ε_i∈{±1}（配对内置换），T = ||mean ε_i D_i||，z = (T_obs−μ)/σ。**门：max z ≥ 5 → AXIS-PRESENT**。报告每窗 cos(d̂_w, V_col_w)（V_col = S 行 colour_space）、投影分离 Cohen's d（描述量）与 **r_norm = ||d_resid||/||d||**（d_resid = d 对 V_col 的残差）。

## 四、E2：补救 patch（S 行材料，dose 1.0，P5h 机器复用）

- **COL 臂**：V_col（=P5h 协议复刻；3877 修正机器后的值为准，≥0.5 → REPLICATION-DRIFT）。
- **JOINT 臂**：V_joint = QR([V_col | d̂_resid])，d̂_resid = d_w − V_col(V_colᵀ d_w) 归一化（秩检查：QR 对角元 |R|>1e-6）。
- **POS 臂**：[d̂_resid] 单独（位置轴不是答案，预期 flip≈0；≥0.5 → POSITION-AXIS-CAUSAL：位置轴因果影响颜色读出，重要异常如实报告）。
- **退化窗处理（v1 修订，smoke 教训）**：某窗 r_norm < 0.1 → 该窗为退化窗（配对差完全落在颜色构型子空间内），跳过 JOINT/POS 臂（记 degenerate）；全部窗退化 → degenerate_all。

## 五、判决门（冻结，按序）

1. min(floor_F, floor_S) < 0.8 → **MATERIAL-WEAK**（不进账本）。
2. max_COL ≥ 0.5 → **REPLICATION-DRIFT**（不进账本）。
3. degenerate_all → **AXIS-ABSENT**（附注：z≥5 时配对一致成分颜色域内，位置轴不存在）。
4. max_POS ≥ 0.5 → **POSITION-AXIS-CAUSAL**（E2：位置轴直接因果影响答案，JOINT 臂只作描述）。
5. zmax ≥ 5 且 max_JOINT ≥ 0.5 且 max_POS < 0.1 → **POSITION-RESCUE**（序列结构候选证实：位置维+颜色维联合承载而颜色单独不承载）。
6. max_JOINT ≥ 0.1 且 max_POS < 0.1 → **POSITION-PARTIAL-RESCUE**。
7. zmax ≥ 5（且 max_JOINT < 0.1）→ **AXIS-READABLE-NOT-CARRYING**（轴可读但非承载——与 P5b/P5d「几何对齐≠参数承载」同构）。
8. 其余 → **AXIS-ABSENT**。

## 六、局限（预先声明）

①patch 只在 S 行（ask-second）上做——F 行对称情形未测；②d_w 只用末位读出行状态，中途位置的状态差未捕获；③颜色身份差（c1 vs c2）残留噪声由随机化吸收、cos 量化，不单独设门；④POS 臂 ≥0.1 但 <0.5 时 JOINT 解释力下降，判决仍按树走（如实并列）。
