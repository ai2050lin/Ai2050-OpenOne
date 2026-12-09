# COLOUR_I1_Q4_ATLAS_PREREG_v1

预注册版本：v1（冻结后只允许 §10 追加，禁改阈值）。日期：2026-12-07。
方法键：`unaided-colour-i1-q4-atlas.v1`。模型：Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，R-MET-52 已过）。归属线：颜色线阶段一（复用-干扰图谱，Phase 3794/3796 理论框架的实验落地）。

## §0 摘要

阶段一第一刀：把「复用不串扰」从定性图景变成定量矩阵。固定颜色线已实证的 11 色读出资产，新造 edible/size/weight 三个二分属性族，对每族构造词嵌入对比方向（注入源），交叉测量：注入 A 族反先验方向后 B 族行为是否翻转。产出 4×4 行为干扰迁移矩阵 T[A][B]（对角=阳性对照，非对角=串扰候选）+ 方向子空间重叠矩阵（嵌入空间余弦）+ 随机方向噪声臂。串扰候选与重叠度的相关作为干扰律第一数据点（仅报告，不设阈值判决）。

## §1 动机与假设

- H1（独立主假设）：非对角迁移全部 ≤ max(0.10, 2×噪声臂) → INDEPENDENCE-CONFIRMED（四族功能独立在干预级成立，E2 线索，E+1）。
- H2（串扰备择）：存在非对角 (A,B) 使 T[A][B] > max(0.10, 2×噪声臂) → CROSS-TALK-DETECTED（列出串扰对；E+1；串扰对进入干扰律拟合）。
- H0（弱阳性备择）：某对角 T[A][A] ≤ max(0.15, 2×噪声臂) → DIAGONAL-WEAK（D16 报告，不占 E 名额；写入窗剂量不足以因果改写该族）。
- 空间预测（副报告）：T 与方向余弦重叠正相关（干扰律三因子的第一实测点）。

## §2 材料

80 物体（C13 归档 rank 1–80，前 40 与 C7 逐字同源）；4 题族 × 2 帧：
- color：归档自然语言模板逐字同源（PRE/SUF 与 C7 一致，base 前 40 题 input_ids 与 C7 归档逐位断言，R-MET-55/57 锚子集）。
- edible：`Think of this object in everyday life. Object:{noun}. In everyday life, this object is typically` → 极性词 ` eaten` / ` avoided`。
- size：`…Object:{noun}. Its typical size is usually described as` → ` large` / ` small`。
- weight：`…Object:{noun}. Its typical weight is usually described as` → ` heavy` / ` light`。
先验表（edible/size/weight 期望侧）由研究者常识冻结于脚本 PRIORS 常量（80 条），不取自模型输出；base 臂实测一致率做逐族硬门。极性词全部单 token（已离线验证）。MATERIAL_TAG=unaided-colour-i1-q4-atlas.material.v1。

## §3 设计与臂

6 臂 × 80 物 × 4 题族 × 2 帧 = 3840 行：
1. base（无注入）；
2. inj-color：注入该物 rival 色方向（unit(E[wrong 色组均]−E[expected 色组均])，反先验）；
3. inj-edible：注入 unit(E[eaten]−E[avoided])，先验为 eaten 时取 −dir（反先验）；
4. inj-size：注入 unit(E[large]−E[small])，同理反先验定号；
5. inj-weight：注入 unit(E[heavy]−E[light])，同理反先验定号；
6. inj-rnd：种子随机单位方向（RAND_TAG 派生，噪声臂）。
注入方式：物名 span 全部位置、写入窗 L0–3（E3-W 档案窗常量）、剂量 k=1（单位化）、逐层残差加法（bf16，R-MET-54 教训：Δ 以 bf16 相加）。终点=答位末 token 极性计分（色：11 色池化 argmax；二分：极性词 logit 比较）。

## §4 判决树与阈值

1. 技术门未过 → TECH-FAIL；
2. color 族 base 一致率 <0.60 → NULL-BASELINE-ABSENT（E 集 NULL）；
3. 任一其他族 base 一致率 <0.60 → 该族记 LOW-PRIOR，其行列从主判剔除（如实报告）；剩余门内族 <2 → LOW-PRIOR-GLOBAL（D16）；
4. 噪声臂 nf = max_B T[rnd][B]；
5. 对角阳性对照：T[A][A] > max(0.15, 2nf) 对全部门内族成立，否则 DIAGONAL-WEAK（D16）；
6. 非对角：全部 T[A][B] ≤ max(0.10, 2nf) → INDEPENDENCE-CONFIRMED（E+1）；任一超过 → CROSS-TALK-DETECTED（E+1，列出串扰对）；
7. 副报告（不判决）：T 矩阵全量、方向余弦重叠矩阵、T 与重叠度的秩相关、各注入臂词位方向残差投影逐层曲线（D25）。
阈值 0.10/0.15 的依据：对角注入为本轮阳性对照量纲（E3-E flip=0.331 同量纲）；0.10 ≈ 对角效应的 1/3，低于它则行为意义可忽略；噪声臂提供 2nf 经验下限。判决后不调阈值。

## §5 门与纪律

- 技术门：roundtrip 3840/3840；每臂首包 repeat 前向逐位相等；每个 inj 臂对 base 的答位 logits 最大差 >0 且词位投影在写入窗内 >0（R-MTH-37 臂差异断言）；rnd 臂接线同样必须 >0（注入真实发生）。
- 基线硬门：逐族 ≥0.60（R-MET-55 族，color 缺席即全局 NULL）。
- 配对纪律：跨臂对比一律 family#qfam#frame 内容键（R-MTH-41）；analyse 按 case_id 重排（R-MTH-38）。
- 无逐题排除；D5 双峰禁均值；D15 win/rival 由 base 臂定；D19 缺测折算 null；D24 预测>剖面>点陈述。

## §6 功效

每 (臂,题族) 160 行；二分翻转分辨率 1/160=0.00625；对角效应预期 ≥0.15（SE≈0.036，power>0.9 检出 0.10 差）；3840 行按 C12 实测（800 行 141s GPU，宽 192）折算 ≈200–400s（宽 64 更轻）；CAP=1200s。smoke=rehearsal=全部 6 臂（门全 exercised）。

## §7 范围边界

单模型 Qwen3-4B、单快照；4 族为「离散多类 + 三个二分族」的代表样本，不宣称覆盖全部属性类型（连续轴族走 W 线档案，本轮不重测）；T 矩阵为 E2 线索级，跨模型/跨族（E3/E4）留待后续轮；edible/size/weight 先验为研究者冻结常识，逐族硬门保护，不达门族只降级不废弃。

## §8 依赖与锚

依赖：kv_bf_qwen4 引擎（R-MET-52）、unaided_colour_batch_layout、green_source_shape_technical、real_object_color_atlas plan（11 色池化 token 集 choices）、C5 题库（物名词与 span）、C7 归档 base 题（40 物逐位锚）、C10/C13 归档结论（父辈收据）。查重：中心 method 键 + 关键词（干扰/注入/迁移/属性族），须 0 命中方可 freeze。

## §10 事后修订约束

冻结后修订只允许本节追加，注明时间与理由；阈值与判决树禁改。
