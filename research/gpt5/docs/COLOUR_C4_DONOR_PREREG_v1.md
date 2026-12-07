# C4 预注册：层 0 注意力供体溯源（COLOUR_C4_DONOR_PREREG_v1）

## 0 一句话
C3 证实层 0 注意力是最大单写入者（单层跌 1.561、恢复召回 0.83）。本轮拆它：把层 0 物名位置的注意力源掩码成「只看自己 / 只看上下文」（+随机位置对照），并把层 0 全部 40 头逐个切断，回答「颜色映射的原料从哪来、哪些头承载」。

## 1 问题与假设
- Q1：att0 跌幅分解——只允许物名→物名（self）跌幅多大？只允许物名→上下文（nonself）多大？两者之和 vs 联合（可加性）。
- Q2：哪些层 0 头显著承载（40 头单切，BH 40 族）；显著头数少（≤8）还是弥散（≥10）。
- Q3：掩码效应是否物名特异（rnd1 同掩码对照）。
- 主假设（自聚合）：SELF-WRITE——att0 的作用是让物名位置读取自己的嵌入再交给 MLP，颜色原料=实体静态身份+权重内映射；备择一（上下文）：CONTEXT-WRITE——上下文 token 嵌入供原料（如问句「颜色」词元预激活）；备择二：MIXED-DONOR；备择三：头级弥散无主导头。
- 机制先验：提示不含任何色词（无档案材料），颜色映射只能来自权重作用于嵌入；self 写法可能性大。

## 2 材料
复用 C1/C2/C3 同一 390 题（逐字节沿用）；随机对照位置沿用共享 MATERIAL_TAG。单模型 Qwen3-14B BF16 单快照。

## 3 干预定义与臂（47）
- base、sham@0。
- 源掩码（mode=mask，只作用层 0，query=目标位置行）：att0-self（物名行只允许 key∈物名 span）；att0-nonself（物名行禁止 key∈物名 span）；att0-self-rnd1 / att0-nonself-rnd1（同掩码施加于 rnd1 位置）。
- att0-none（层 0 物名位置 att 输出置零，参照臂——须复现 C3 att-cut1@0 的 1.561 量级，作跨轮锚）。
- att0-h{0..39}：层 0 单头切断（头 h 的 z 切片在物名 query 行置零后过 o_proj），40 臂。
共 2+4+1+40 = 47 臂。MLP 通道与 B1+ 层不在本轮（C3 已覆盖）。

## 4 终点
同 C3（KL、M、首 token、胜出改变）。机制剖面（存档）：层 0 base 臂物名行逐头 o_proj 输入切片范数（40 维，供头级对照）；B34 G⁺/前 8 头范数照旧。

## 5 判据
- D_self / D_nonself / D_none：Mb−Ma(臂)，整群自助 2000；过门=d≥0.20 且下界>0 且 p<0.05（R-MET-50）；退化护栏（R-MET-49）。
- 掩码可加性：A_mask=D_self+D_nonself−D_none；lo>0→SUB（掩码重叠冗余），hi<0→SUPER。
- 头级：drop_h=Bb−M(att0-h{h})，BH 5%（族=40）+方向门（d≥0.20）；显著头 ≤8 → HEADS:{列表}，≥10 → HEADS-SPREAD；与层 0 逐头贡献范数剖面（描述性）对照。
- 特异性：Δspec_mask=(D_self−D_self-rnd1 与 D_nonself−D_nonself-rnd1 各自 bootstat，BH 2 族+方向门)；spec_any 任一过 → COLOUR-SPECIFIC。
- 参照锚：D_none 均值与 C3 att-cut1@0（1.561）相差 >0.5 → 记 CROSS-ROUND-DRIFT 警示（非硬门，报告级）。
- D_none 不过 → NO-LAYER0-ATT-SIGNAL（排除集条款：层 0 注意力不承载写入，须修 C3 读法）。

## 6 判决树
1 技术门未过 → TECH-FAIL。2 D_none 不过 → NO-LAYER0-ATT-SIGNAL。3 否则 verdict = {SELF-WRITE|CONTEXT-WRITE|MIXED-DONOR} {HEADS:{…}|HEADS-SPREAD|HEAD-UNRESOLVED} {MASK-SUB|MASK-ADD|MASK-SUPER} {COLOUR-SPECIFIC|NOT-COLOUR-SPECIFIC}。判决后不调阈值（修订 §10）。

## 7 技术门与接线门
390/390 基线逐值锚；末包重复前向逐位相等；sham KL≤0.02；接线自检：|att0-self−att0-none| 与 |att0-h0−base| logits 最大差 >0（掩码与单头切断必须真实改变前向）。projected < CAP/2。

## 8 功效与预算
n=195 整群自助（d=0.20 功效 0.993）；GPU 预算 5400 s；47 臂 ≈1.24×C3 → projected ≈1250 s。

## 9 排除集条款与边界
- self/nonself 掩码只作用层 0 的物名（或 rnd1）query 行；其他行不受影响；不干预 MLP 与 B1+ 层。
- SELF-WRITE 不等于「映射在权重里」的充分证明（MLP 仍需配合），只否定「上下文供原料」；CONTEXT-WRITE 同理对称。
- 头级切断每头独立 BH，头间交互（C3 超可加教训）使单头跌幅低估联合贡献；HEAD-UNRESOLVED 时不入排除集。
- E 集：若 SELF-WRITE 成立，「层 0 颜色原料来自上下文汇聚」子空间排除（+1）；若 CONTEXT-WRITE 成立，反向排除；均不成立记 NULL。

## 10 追加修订
### §10.1 掩码语义映射反置（判决后记录，2026-12-05）
§1 的假设-观测映射写反了：SELF-WRITE（自聚合）的正确证据模式是 **att0-self 保留行为（跌幅不显著）+ att0-nonself 崩（跌幅显著）**——「只许看自己还能活 = 原料在自己」，而非反之。冻结脚本按 §1 字面映射产出标签 CONTEXT-WRITE，与机制语义相反。处理：archive 结论按冻结状态保留不动；科学读法以原始数值为准（见 MEMO 3774 §6 修正读法）。候选规则 R-MET-53：掩码类判据的「保留=支持」方向必须在预注册中写明符号，禁用「哪臂跌幅大就归哪臂」的字面映射。
### §10.2 修正后的排除判定
数据（self 0.041 不显著 / nonself 3.164 显著 / none 1.561 复现 C3 锚 / rnd 对照无害）支持：层 0 注意力写入的原料**不来自上下文**（self-only 完整保留行为 → 上下文非必需）→ §9 的排除条款按修正语义执行：「层 0 颜色原料来自上下文汇聚」入排除集（E +1）。另有新线索：nonself（强制上下文、禁止自看）跌幅 3.164 > none（完全无注意力）1.561 → 无自看时上下文汇聚是破坏性干扰；40 头单切全部 ≈0 而整层切 1.561 → 层 0 自读效应在头间完全弥散（头级超可加）。

