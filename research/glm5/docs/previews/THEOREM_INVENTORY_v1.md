# THEOREM_INVENTORY v1 — 模型特异件清单(P4082 冻结重估)

> 生成时间 2026-12-13 00:31。来源:THEORY_COMPOSITION v3.4/v3.5 + MEMO 冻结 phase。每条绑定存在性向量 [GLM, qwen, gemma];REQUIRED=干预级必需件,PRESENT=有直接证据未证必要性,ABSENT=已证缺失/反号,REFUTED=主张被否证,UNKNOWN=未检验,N/A=不适用。赋值依据 PREREG_v1.md 第 4 节预注册。

### T1 方向使能轴(ISA 条件轴)

- **主张**: 条件化行为(沿轴写入/损伤敏感)依赖一个稳定的类级方向轴;该轴是使能件而非仅仅关联标记。
- **存在性向量**: [GLM=REQUIRED, qwen=REQUIRED, gemma=ABSENT]
- **证据**: P4053, P4067, P4068, P4077
- **可证伪条件**: 任一模型在轴消融无害且去轴也无益(排除漂移噪声解释)的新干预证据;或发现轴效应可由低秩共线变量完全复现(轴非特异)。
- **状态**: PARTIAL

### T2 幅度使能(压范数=顺条件几何)

- **主张**: 在读出位对各向同性缩放 ISA 态范数(剂量 c=mean rho)可复现 perp 注入的大部分改善;幅度标量承载独立使能信息。
- **存在性向量**: [GLM=REQUIRED, qwen=ABSENT, gemma=ABSENT]
- **证据**: P4071, P4076, P4072, P4077
- **可证伪条件**: GLM 上逐句范数匹配(scale_ps)不再复现改善;或发现改善可完全由方向分量解释(范数通道冗余)。
- **状态**: CLOSED

### T3 条件化范数符号律(符号决定益/害)

- **主张**: 【否证登记】该律主张条件化范数差的符号跨模型决定 scale 益/害。P4077 gemma 深 gap 近零(z31=-0.12)预测 NEAR_ZERO 却实测有害 -1.09,预测被否证。
- **存在性向量**: [GLM=REFUTED, qwen=REFUTED, gemma=REFUTED]
- **证据**: P4077
- **可证伪条件**: 本条即否证登记条;复活条件=发现符号律适用的更窄条件类(如同号 gap 子族),并预注册后 n>=3 复现。
- **状态**: CLOSED

### T4 层内幅度律(|gap| 大 -> 扰动敏感)

- **主张**: 同一模型内部,条件化范数差越强的层对扰动越敏感(scale 与 perp 损伤剖面共变)。
- **存在性向量**: [GLM=UNKNOWN, qwen=PRESENT, gemma=REFUTED]
- **证据**: P4078, P4080
- **可证伪条件**: qwen 换句子族/剂量网格下 spearman 变号或不显著;GLM 跨层剖面(先修 P4080 剂量混淆)显示同律成立则向量升 REQUIRED。
- **状态**: PARTIAL

### T5 罚域 100% 位于 L38 MLP 输出域(GLM)

- **主张**: GLM 条件化罚的全部行为效应可定位于 L38 MLP 输出域(GAIN3 69.5%,#4131 偏离 80%),pos0 读出。
- **存在性向量**: [GLM=REQUIRED, qwen=N/A, gemma=N/A]
- **证据**: P3986, P3985
- **可证伪条件**: L38 MLP 输出域以外的域(如 L37/attention 输出)在等价消融下产生不可忽略的独立罚份额。
- **状态**: CLOSED

### T6 补偿=级联(MLP OPEN5 + attention 分布 head,镜像特异)

- **主张**: GLM 对罚域损伤的补偿不是单点回滚,而是 MLP OPEN5 与 attention 分布 head 的级联,镜像特异。
- **存在性向量**: [GLM=PRESENT, qwen=N/A, gemma=N/A]
- **证据**: P3984, P3988, P3985
- **可证伪条件**: 单点关闭 OPEN5/head 即消除全部补偿(级联降级为单点);或补偿在非镜像条件下同样出现(特异否证)。
- **状态**: PARTIAL

### T7 对比度/态携带双通道

- **主张**: 类级信息走差分通道(ISA-BASE,无实体词法),实体表面信息走态携带通道(两态共有,不进差分);两通道互不混入。
- **存在性向量**: [GLM=PRESENT, qwen=UNKNOWN, gemma=UNKNOWN]
- **证据**: P4070, P4079, P4081
- **可证伪条件**: 任一模型差分方向在 norm-lens 口径下出现实体词法(z>=2 单调带);或态携带成分随条件化系统性改变。
- **状态**: OPEN

### T8 实体表面词态携带贯穿性(残留候选)

- **主张**: GLM 实体表面词的线性痕迹在 norm-lens 口径下 L20->L38 单调渐强且两态共有,提示贯穿性残留而非浅层一次性消费;残留 vs 重写未裁决。
- **存在性向量**: [GLM=PRESENT, qwen=UNKNOWN, gemma=UNKNOWN]
- **证据**: P4079, P4081
- **可证伪条件**: 层间连续性追踪显示深层词法方向与浅层不连续(重写);或缓存/消融浅层词法痕迹即消除深层可读性。
- **状态**: OPEN

### T9 gemma 漂移噪声(类共享几何再对准)

- **主张**: gemma 深层漂移轴是类共享、语义非特异的几何再对准噪声;去除它改善行为(去轴 +0.55)。
- **存在性向量**: [GLM=N/A, qwen=N/A, gemma=REQUIRED]
- **证据**: P4065, P4077
- **可证伪条件**: gemma 上构造类内/类间对照后漂移方向显示实体或语义判别信息(非构造循环);或去轴增益消失于更大留出集。
- **状态**: PARTIAL

### T10 首内容位协议/巨激活(GLM)

- **主张**: GLM 巨激活=首内容位属性,带 BOS 带内;是条件齿轮组的结构性前提之一。
- **存在性向量**: [GLM=PRESENT, qwen=UNKNOWN, gemma=UNKNOWN]
- **证据**: P3971, P3979
- **可证伪条件**: qwen/gemma 复测首内容位协议发现等价结构缺失或移位(向量改 ABSENT);或 GLM 巨激活在带外条件同样出现(协议放松)。
- **状态**: PARTIAL

### T11 COMP-SINK 符号分化

- **主张**: COMP-SINK 的 c1 符号跨模型分化:GLM c1<0 / Qwen3 c1>0 / gemma OOD(带外不裁缺位);KO 伤 loss 却改善 CE。
- **存在性向量**: [GLM=PRESENT, qwen=PRESENT, gemma=ABSENT]
- **证据**: P3969, P4023
- **可证伪条件**: gemma 在带内条件复测出现 c1 可测且符号并入序列;或 GLM/qwen 在新材料上符号翻转。
- **状态**: CLOSED

### T12 gamma 谱分化

- **主张**: gamma(条件化方向谱指数)跨模型分化:GLM -0.108 / gemma -0.680 / qwen2 +0.002 / qwen3 +0.139。
- **存在性向量**: [GLM=PRESENT, qwen=PRESENT, gemma=PRESENT]
- **证据**: P3972, P3973
- **可证伪条件**: 统一口径复测下某模型 gamma 移入他模型区间且材料族受控;或发现 gamma 谱为材料族伪影(各模型同材料重测收敛)。
- **状态**: OPEN

## 统计

- 条目数: 12; 状态分布: CLOSED=4, OPEN=3, PARTIAL=5
- 特异件速览: 幅度使能=GLM 特有(T2);方向使能=GLM/qwen 共有、gemma 缺失(T1);漂移噪声=gemma 特有(T9);罚域/补偿=GLM 已证(T5/T6);双通道与贯穿性=GLM 已证、qwen/gemma 待测(T7/T8)。
- 使用规则: 引用任何特异件主张时必须携带本清单版本号与对应 phase;向量分量升级(UNKNOWN->PRESENT 等)需新 phase 冻结证据,禁止就地改值。
