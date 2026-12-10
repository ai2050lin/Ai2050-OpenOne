# COLOUR_P5O_GLM9_AVOIDDISSECT_PREREG_v1

Phase 3876. Freeze: 2026-12-09. E1, GPU（GLM-9B，串行于 P5n 之后）。

## 一、动机

P5l（3873）硬伤①②：L2-L18 asked-span 注意量低于随机 span 背景（1/10–1/20），机制未解剖——是**位置/局部性先验**（早期注意质量集中在近查询端，asked span 位于句中远处因此低）还是**内容性回避**（asked 词位内容本身被抑制）？P5l 的 rand span 是全序列随机连续 span，多数落在近端，其「背景」本身就含位置偏差，不能作为内容中性的对照。

## 二、方法：群体距离核对照（无额外前向）

材料 = P3i/P5c/P5l 同款 gen_material_v2() single-ask 行（198 行）；捕获块 {2,4,6,8,10,12,14,16,20,24} 末位读出行注意力概率（P5c 机器复用）。

- **留词位距离核** k(δ)：δ = 末位查询 token 的 token 距离。**排除所有 span 类 token（ground_color/size/texture 值词位与 attr_name）后**，k(δ) = 其余中性 token 在 |δ′−δ|≤2 移动窗口内的平均注意质量（行×头池化；窗口内无观测时回退 ±4/±6）。排除理由：模板锁定使 asked 位置带在群体核中被自身吸收（循环性），留词位核才构成「asked 词位 vs 同距离带中性 token」的干净对照。每行以 asked 词位 token 距离处 k(δ) 均值预测 pred_i；观测 obs_i = 该行 asked token 实际质量（头均）。
- **比值剖面** ratio(b) = median_i (obs_i / pred_i)。ratio≈1 → asked 词位的低量完全由其**位置带**解释（早期注意=位置先验）；ratio<<1 → **内容性抑制**（同距离带中性 token 拿得到质量而 asked 词位拿不到）；ratio>>1 → 内容性吸引。
- 描述量（进 v6）：①归一化熵 H_norm（每行每头有效列熵 / log(n_valid)，行头均）；②局部质量占比（δ≤8 质量 / 全部质量）；③qspan（question 内属性词 token，近端）obs/pred 比值——位置先验预言其 ratio≈1 且绝对量高；④P5l 式 unconstrained rand span 对照（连续性锚）。

## 三、判决门（冻结）

- ANCHOR-FAIL：L24 asked 与 P5l report 值 0.0841 偏差 >±20% → 机器异常，不进账本。
- 早期集 E=(2,4,6,8,10,12,14,16)，median ratio 记 r(b)：
  - **POSITION-LOCALITY**：r(b)∈[0.7, 1.5] 于 ≥6/8 早期块——早期回避=位置先验主导，词位「在场地但不被注视」的机制坐实为局部性核。
  - **CONTENT-AVOIDANCE**：r(b)<0.7 于 ≥6/8 早期块——同位置带典型质量存在而 asked 词位被内容性抑制。
  - **EARLY-ATTRACTION**：r(b)>1.5 于 ≥6/8 早期块——asked 词位反而被吸引（异常，如实报告）。
  - **EARLY-AVOID-MIXED**：其余。

## 四、局限（预先声明）

①留词位核排除 span 类 token 后，中性池在同一 δ 带内由功能词/名词/标点构成——若 asked 词位的低量源于「任何实词在该带都低」而非属性内容特异，ratio≈1 会把它归入位置带；本实验只区分**位置带** vs **asked 词位内容**两层，实词-功能词差异留待后续；②只测末位读出行（P5l 硬伤③继承）；③移动窗口 ±2 平滑使核在词位边界处有少量泄漏（窗口内可能含其他行同类值词），方向为保守（把内容差异往比值 1 方向拉）；④熵剖面为描述量，无独立判决门。
