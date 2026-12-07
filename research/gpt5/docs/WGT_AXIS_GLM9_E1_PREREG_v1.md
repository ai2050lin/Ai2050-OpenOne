# COLOUR→WGT W1 预注册：重量/尺寸幅度轴 E1（GLM4-9B）v1

Phase 3781（预留 2026-12-05 22:33）。颜色线（3763–3780）收官后的属性域迁移第一轮：把颜色流水线的 E1 剖面步平移到重量/尺寸。**单 base 臂、无干预——结论词按 D10 上限为 E1 剖面规律。**

## 0 查重与排除集边界（必须先读）

- `pat_q6b_neg_attribute_low_rank_reuse`（Q6-B，2026-11-01）：否证的是**行为级 log-prob 矩阵**的低秩因式分解（Qwen3-4B，28 物体×12 属性值）。条目明文 `does not exclude ... in the residual geometry rather than in the behavioural table`，且其正面结论「pointer into a closed codebook」与本轮假设方向一致。**本轮不重测行为矩阵补全，只测残差几何。**
- `pat_q6b2_neg_shared_middle_word_geometry`：Q6-B2 提及「established colour and size directions」（差向量口径，中文 Qwen3-4B）。本轮是 **GLM4-9B + held-out 预测 + 幅值单调性**，为升格验证而非重复。
- Q 线关闭禁开「Q6 新变体」：本轮注册为**颜色线扩展家族（W 线）**，问题形态不同（幅度轴 vs 复用代数形式），不占用 Q 家族预算。
- 中心查重：method 键 `unaided-wgt-axis-glm9.v1` + 关键词（重量/尺寸/幅度轴）检索，无同口径运行后方可 freeze。

## 1 问题（预测型判据优先，D24）

Q1（主判）：GLM4-9B 残差流中，物体典型重量/尺寸排序能否由「幅度方向」上的投影**在 held-out 物体上预测**（排序 ρ + 极性符号预测）？——即重量/尺寸是否沿一条共享量级轴编码（幅度形态），区别于颜色的 11 方向平表（类别形态）。
Q2（报告级）：写入/读取窗口在哪几层（全层剖面，D25）？尺寸轴与重量轴方向夹角多少（同轴还是两轴）？

## 2 材料

- 40 个常识名词，预注册典型尺寸序（1=最小）与重量序（1=最轻），重量序 = 尺寸序去掉 {dolphin,moose,bear,shark,giraffe,hippo} 的重排（海豚轻于驼鹿/熊，鲨鱼重于熊，长颈鹿轻于河马），其余同名次；tokenizer roundtrip 校验、≤6 token（pigeon/hedgehog/dolphin/giraffe 为 5 token，decode 精确）。
- **A 档（行为/可用性，160 题）**：`Q: Is a/an {noun} {w1} or {w2}?\nA: A/An {noun} is`（首版模板 `A:` 直接收口时模型续写 'A/The/An' 起句而非形容词——排练实测 top token 全为冠词/代词，acc=0.000；launch 前修正为续写落点在形容词上，修正记录于本节），size ∈ (big,small)、weight ∈ (heavy,light)，两种形容词顺序各半。判据：续写首 token（含前导空格变体）∈ 正确极性词集（词 id 集 = 'Ġword' 与裸词变体并集，取两词集内最大 logit 定预测）。地板 0.50（二选一，D4）。
- **B 档（机制探针，80 题）**：`The {size|weight} of a/an {noun} is`——抓末位残差全部 40 层（fp16）+ 首 token 补全报告。
- 位置偏置对照：A 档形容词顺序 swap 对称，准确率按顺序分层报告。

## 3 布局与臂

单 base 臂，批 16 右对齐 pad。方向构造（每属性、每层独立）：**derivation 半 = 属性序奇数序位（20 物体）**，其上 high/low = 序位大于/小于 derivation 中位数（各 10）；d_l = normalize(mean(res_high)−mean(res_low))。**held-out 半 = 偶数序位（20 物体）**，全程不参与任何方向构造或层选择。

## 4 终点与技术门

- 行为终点：A 档首 token 极性正确（每属性 80 题）。
- 机制终点（held-out）：Spearman ρ(rank, proj) 与极性符号预测准确率（sign acc，地板 0.50）。
- 技术门：roundtrip 全量逐位；每档 repeat 前向逐位相等。
- 零分布（R-MET-47/51，判据按零分布倍数写）：①held-out 秩置换 2000 次 → null_ρ 分布，p=(1+#≥obs)/(1+2000)；②随机方向锚（单位高斯，种子 sha256('wgt-random-directions|not-'+MATERIAL_TAG) 解耦）→ 报告级。

## 5 主判据与判决树

- **可用性门**：每属性 A 档 acc ≥0.75（n=80，二项 p<0.001 才有意义）；任一属性 <0.60 → `BASELINE-WEAK`（轴结果只作线索附注）。
- **AXIS-MONOTONE（每属性）**：ρ_ho(L\*) ≥0.40 且 ≥null_p95 且 p_perm<0.05 且极性符号预测 ≥0.70（投影先按 derivation 半均值居中再判符号——先扣共同分量，D15）且非退化。L\* = |ρ_der| 最大的层（**仅用 derivation 选层**）。
- **AXIS-PARTIAL（每属性）**：ρ_ho ≥0.25 且 p_perm<0.05 且 sign acc ≥0.65。
- 合并：两属性 AXIS-MONOTONE → `AXIS-MONOTONE（两属性）`；恰一属性 → `AXIS-MONOTONE（单属性）`；无 MONOTONE 有 PARTIAL → `AXIS-PARTIAL`；否则 `NO-AXIS`。
- 备择：技术门败 → TECH-FAIL；行为不可用 → BASELINE-WEAK；两属性全 NO-AXIS → NO-AXIS（= 尺寸/重量不走幅度轴形态，如实记录，W 线 E 集 +1）。
- 报告级（不影响判决）：V3 跨属性 cos(d_size, d_weight) + 物体名 size/weight 序相关（世界相关基线）；V4 全层 ρ_der/ρ_ho 曲线（D25）；混杂 ρ(rank, prompt token 数)；随机方向锚 ρ。

## 6 功效

held-out n=20/属性：Spearman 单侧 α=0.05 临界 ρ≈0.38 ⇒ MDE ≈0.40（低于 AXIS-MONOTONE 阈 0.40 边缘一致，如实报告，D19/D23）；sign acc 0.75 对应二项 p≈0.021。A 档每属性 n=80，acc 0.75 门的功效 >0.99。预算 GPU 1500 s（240 题 × ≤96 token × 40 层残差抓取）。

## 7 范围

单模型单快照（GLM4-9B BF16）；英文材料；E1 only——**不得**写「机制是 M」，只写「分布形状/可预测规律」；跨属性同轴判断是报告级线索；Q6-B 边界条款全文引用（§0）。升格路径：若本轮 AXIS-MONOTONE，下一轮 W2 方向注入（E2）+ 跨模型（E3）。
