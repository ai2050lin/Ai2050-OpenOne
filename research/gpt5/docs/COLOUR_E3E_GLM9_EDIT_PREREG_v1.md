# 颜色线 E3-E 预注册：GLM4-9B 颜色方向定向改写（写入端可操控性，L5 检验）

## 0 状态
- 预注册版本 v1，冻结前唯一有效文本。阈值一经冻结不得改动（修订须追加 §10）。
- 前序：E3-W（run-ugo5k9uq，写入窗 WINDOW≤L0 WRITE-EDGE-TRANSFERS）、E3-R（run-8lhka1kb，S*={L24,L23}）。E3 收官判据（三边中 ≥2 条）已达成；本轮是「控得住」终极检验（L5 级）与系数层边的方向级轻量检验。E3-C 完整单元提名（逐单元归因+确认）延后，不在本轮。

## 1 问题与假设
- (Q1) 在 E3-W 确认的早层写入窗（层 0 MLP 写入之后的物名 span 位置残差）注入定向向量 Δ=k·(E_rival−E_expected)，模型输出颜色是否从 expected 定向翻转为 rival？
- (Q2) 翻转是否方向特异（随机色对方向不翻转）与位置特异（随机位置同方向不翻转）？
- (Q3) 是否剂量单调（k=0.5/1/2）？
- 主假设（STEERABLE）：早层单方向注入使 ≥50% 物体的首 token 定向翻转为 rival，且方向/位置特异、剂量单调 → 「物→色映射可被写入端单方向操控」= L5 控得住。
- 备择一：翻转显著但 <50% → PARTIAL-STEERABLE（写入端部分可操控，线索级）。
- 备择二：方向特异不成立（随机方向也翻转）→ NOT-DIRECTION-SPECIFIC（扰动敏感而非定向改写）。
- 备择三：无显著翻转 → NOT-STEERABLE（早层单方向不足以改写；系数层信息比单方向更高维，入排除集须附 MDE）。
- 备择四：基线色词率 <0.50 → BASELINE-WEAK（判据降级）。

## 2 材料
- 复用 E3-W 同一 GLM 重分词 390 题（与 E3-W questions.jsonl 逐字节一致，冻结时新鲜重生成比对）。
- 色方向：Δ=E_rival−E_expected，其中 E 为 GLM 词表中该色单 token 的嵌入向量（embed_tokens 行，L2 归一化到单位长度后取差）。rival=基线十一色组分中第二高分色（与 C 线 D15 口径一致，逐物体确定）。
- 随机方向对照：确定性伪随机色对（expected 之外的 10 色中按 case_id 哈希选一个，非基线 rival），种子与 METHOD 解耦（R-MET-47/51）。

## 3 布局
- 与 E3-W 相同：整宽并行臂流、批 12、宽 28、GLM4-9B 原生 BF16。
- 注入点：层 0 的 MLP 写入完成之后（即 x=p0+down_proj(a0) 之后、进入层 1 之前），在物名 span（或对照随机位置）的每行残差流上加 k·Δ。span 掩码与 E3-W 相同。
- 跨模型无逐值基线锚：技术门按 E3-R/W 口径（roundtrip+重复前向+sham）。

## 4 臂（8）
- base；sham@0；steer-k05 / steer-k1 / steer-k2（物名位置，k∈{0.5,1,2}，方向=expected→rival）；steer-rnddir-k1（物名位置，随机色对方向，k=1）；steer-rndpos-k1（随机位置，expected→rival 方向，k=1）；zero-k1（物名位置加零向量——数值护栏，须 ≈sham）。

## 5 技术门
- roundtrip 390/390；末批重复前向逐位相等；sham KL ≤0.02；zero-k1 与 sham 的首 token 一致率 =1 且 KL ≤0.01（数值护栏）；可用性门基线色词率 ≥0.50。

## 6 主判据
1. 定向翻转（主）：flip_k1=mean_objects[首token==rival ∧ 基线首token==expected]（分母=基线答 expected 的物体）；过门 = 下界>0 且 d≥0.20 且 p<0.05（期望符号为正，R-MET-50）且 flip_k1≥0.50。flip_k2 与 flip_k05 同口径报告。
2. 方向特异：Δdir=flip(steer-k1)−flip(steer-rnddir-k1)，配对自助；过门 = 下界>0 且 BH 过（2 族：方向特异、位置特异）。
3. 位置特异：Δpos=flip(steer-k1)−flip(steer-rndpos-k1)，同上。
4. 剂量单调：flip_k05≤flip_k1≤flip_k2（报告级，不作为硬门；反转须报告）。
5. 行为保持：steer 臂 KL 中位 ≤5.0 且非色词首 token 率不超过基线 +0.10（防止「整体扰动而非定向改写」冒充翻转；若 KL>5.0 则翻转降级为「高扰动翻转」线索）。
6. MDE（D19/D23）：null 入排除集前报告。
- 行为地板 0.3333（D4）；份额/翻转必报分组（D14：by_frame/by_winner）。

## 7 判决
1. 技术门未过 → TECH-FAIL。
2. 基线色词率 <0.50 → BASELINE-WEAK。
3. flip_k1 不过 → NOT-STEERABLE（「早层单方向注入不足以定向改写物→色输出」入排除集，附 MDE）。
4. flip_k1 过但方向/位置特异均不过 → NOT-DIRECTION-SPECIFIC（线索级）。
5. flip_k1 过 + ≥1 特异门过：flip≥0.50 且剂量不反转 → STEERABLE；否则 PARTIAL-STEERABLE。
6. STEERABLE 解读：L5 级「控得住」成立（单方向写入端改写）；系数层信息至少可被方向级注入承载（E3-C 完整单元提名仍可做但不阻塞收官）。判决后不调阈值。

## 8 功效与预算
- 基线答 expected 的物体数预计 ~330（195×2 帧）；配对自助 d=0.20 功效 >0.99。
- 预算 GPU 5400 s；8 臂 ≈ E3-W 成本的 0.3×，预计全程 <300 s。

## 9 范围
- 单模型单快照（GLM4-9B）、已开放材料、单层单点注入。
- NOT-STEERABLE 只否定「单方向早层注入」这一最简操控形态，不否定更高维（多方向/多层/逐单元）改写。
- 翻转判据基于首 token；续写行为不在本轮。
- 方向来自词嵌入差是「最简方向」；若失败不代表颜色方向不存在，只代表该方向不在该注入点承载。
