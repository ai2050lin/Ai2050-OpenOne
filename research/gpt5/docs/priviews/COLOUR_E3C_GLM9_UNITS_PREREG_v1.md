# COLOUR_E3C_GLM9_UNITS_PREREG_v1

**日期**：2026-12-05 ｜ **模型**：GLM4-9B（glm-4-9b-chat-hf，BF16 单快照）｜ **线**：颜色破解 E3 收官第三边（系数层）
**前序**：E3-R（读出窗 S*={L24,L23}）、E3-W（写入窗 MLP 首层 80% 全量，onset=1）、E3-E（早层词嵌入差方向注入 flip 0.331 d=0.772 PARTIAL-STEERABLE）。E3-C 补齐最后一条边：物名位置 MLP 逐单元级「归因提名 + 因果确认」，Qwen B2/B34 口径移植。

## 1 研究问题
(Q1) GLM4-9B 物名位置各层 MLP 中间单元（SwiGLU 隐单元，13696/层）中，哪些单元的激活跨物体被「物体的 expected 颜色」系统性地解释（交叉拟合提名）？
(Q2) 把 expected-case 的提名单元激活贡献替换为同模板供体 case（expected 色 = 基线第二高分色）的激活贡献，首 token 颜色是否翻转为供体色（rival→rival 交换，B34 口径）？
(Q3) 该翻转是否单元集特异（同规模随机 32 单元交换不翻转）？交叉率（翻到第三色）是否低？层剖面（flip 随层秩）是否集中？

## 2 材料
复用 E3-W/E3-E 同一 GLM 重分词 390 题（195 物体 × 2 frame，逐字节一致；冻结时新鲜重生成比对）。十一色 token 集、基线 win/rival（D15 口径）判定与 E3-E 完全一致。单模型 GLM4-9B 原生 BF16 单快照；跨模型无逐值基线锚，技术门按 E3-R/W/E 口径（roundtrip 390/390 + 重复前向位级 + zero 护栏 + 接线门）。

## 3 阶段 A：归因提名（趟 1，基线前向）
- 基线前向逐层抓取物名 span 池化的 MLP 中间激活 a(l) ∈ R^13696（SwiGLU：act_fn(gate)·up）。
- 物体分半：195 物体按 family_id 排序奇偶分半（half-A 98 物 / half-B 97 物）。
- 每层每单元 i：eta²_A(i) = 单因素 ANOVA 效应量（激活 ~ expected 色组，限基线答 expected 的行，组内 n≥2）；eta²_B 同理。**提名分 score(l,i) = min(eta²_A, eta²_B)**（交叉拟合 held-out 口径，R-MET 精神：半 A 提名半 B 验证）。
- G⁺(l) = score top-32 单元/层；层序按 score(l) 总分降序 → TOP10 层（秩 r0..r9，r0=峰层）。归因分数矩阵 (40,13696)、G⁺ 索引、提名单元激活 (390,40,32) 落盘复核。

## 4 阶段 B：因果确认（趟 2，23 臂整宽并行）
- 臂：base；sham@0；zero@peak（数值护栏）；对 TOP10 层每层两臂：swapG-r{r}（G⁺ 交换）、swapR-r{r}（随机 32 单元交换，层级固定种子排除 G⁺）。共 23 臂。
- 注入：层 l MLP down_proj 输出后残差、物名 span 位置，dv = down_proj[:,G⁺]·(a_j[G⁺]−a_i[G⁺])（bf16 截断）；a 取趟 1 缓存。
- 供体 j 规则（预注册）：候选 = 同 frame 且 win(j)==rival(i)；多个取 case_id SHA256 哈希最小者；无候选 → 同 frame win(j)≠win(i) 哈希最小者（终点改为供体 win 色集）；两者皆无 → donor_none，该行退出 flip 分母并报告数量。

## 5 端点与门
- 行为终点：首 token 是否 ∈ 供体 win 色集（flip）；全词表 KL(基线‖臂)；交叉率（首 token ∈ 十一色中第三色集）；行为地板 0.3333（D4）。
- 技术门：roundtrip 390/390；末批重复前向位级；sham KL ≤0.02；zero@peak 与 base 首 token 一致率 =1 且 KL ≤0.01；基线色词率 ≥0.50。任一不过 → TECH-FAIL。
- 主判据（峰层 r0）：flip_r0 = 物体整群自助 2000 次均值；过门 = d≥0.20 且下界>0 且双侧 p<0.05（R-MET-50，期望符号正）且 flip_r0 ≥ 0.20（零分布=随机 32 单元臂 flip 基率 ≈1/11≈0.09 的 2.2 倍）。
- 特异门：Δ_r = flip_r − fliprand_r 配对自助（d≥0.20、下界>0、p<0.05），TOP10 层 BH 5%。
- 行为保持：swapG-r0 KL 中位 ≤5.0 且非色词首 token 率 ≤基线+0.10，否则降级「高扰动翻转」线索。
- 交叉门：swapG-r0 交叉率 ≤0.02。
- MDE（D19/D23）：null 分支必报。

## 6 判决树
1. 技术门未过 → TECH-FAIL。2. 基线色词率 <0.50 → BASELINE-WEAK。
3. flip_r0 不过 → NOT-UNIT-STEERABLE（「物名位置 MLP 单元激活交换不足以定向改写物→色输出（MDE flip≈x）」入排除集）。
4. flip_r0 过但峰层 Δ 特异不过 → NOT-UNIT-SPECIFIC（线索）。
5. flip_r0 过 + Δ_r0 特异过 + 交叉门过 + 行为保持过：层剖面 ≥3 层 Δ 过 BH → UNIT-CONFIRMED（系数层边成立：单元级集合携色且可定向交换）；否则 PARTIAL-UNIT。
判决后不调阈值；修订须预注册追加 §10。

## 7 功效与预算
基线答 expected 行预计 ~330；d=0.20 功效 >0.99。预算 GPU 5400 s（趟 1 ≈ E3-E 基线成本；趟 2 23 臂 ≈ E3-W 30 臂量级）；批 12、宽 28，与 E3-W/E 相同。

## 8 范围
单模型单快照、已开放材料、物名位置单点交换、首 token 判据（续写不在本轮）。NOT-UNIT-STEERABLE 只否定「物名位置 MLP 单元激活交换」这一形态；GLM 单元可能以分布式（>32 单元）或注意力通道携色。归因 eta² 是组间剖面不是因果（E 级用词：剖面可叫规律，交换确认后只叫线索→确认后称「单元级承载证据」）。

## 9 自检（synthetic 五场景）
confirmed（峰层 flip 0.8/Δ 过/交叉 0）→ UNIT-CONFIRMED；partial（flip 过、Δ 不过）→ NOT-UNIT-SPECIFIC（线索）；flat（无效应）→ NOT-UNIT-STEERABLE；degenerate（零方差）→ 护栏触发报告；baseline-weak（色词率 0.3）→ BASELINE-WEAK。
