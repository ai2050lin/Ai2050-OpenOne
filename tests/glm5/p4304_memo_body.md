### 定位

理论升版：v3.32（v3.31 + P4297-P4303 六相并入）。取号 4304，纯文档。交付=`research/glm5/docs/previews/THEORY_COMPOSITION_v3.32.md`。

### 中心新增：跨模型分层图景

**跨模型普适层**（读出/传播）：AX7 传播保守三模型全 C（qwen +1.071/gemma +0.920/glm +2.167 全无翻号）；AX6 读出竞争全 C 维持；传播画像三分谱（qwen 温和单调 amp 1.30/gemma 强调制-回归 amp 0.96 不镜像/glm 写入放大-回弹 amp 19.8）——增益动力学模型特异，符号保持普适。

**实现形态模型特异层**（写入端）：glm=低秩模式×支撑集（尖锐谱+类特异 KO 9/12）；qwen=P4303 MIXED 0.4716+平坦谱 PR=0+弱绑定+准全局 KO（p=0.148）——「模式×支撑集门控合作」降格为 glm 形态；跨模型普适=「无单参数地址+晚层 MLP 主承载+广谱/特异分工连续谱」（glm 占特异端、qwen 占准全局端、gemma OPEN）。模式承载=类属性（P4300）写入 AX4 公理域。

### 公理表现役状态

AX1 [C,P,P]/AX2 [C,O,O]/AX3 [C,P,O]/AX4 [C,P 分化具体化/O]/AX5 [C,C,P]/**AX6 [C,C,C]**/**AX7 三模型全 C（P4302 盲预测①命中）**。盲预测机制制度化：公理化产出冻结盲预测→GPU 相直接检验。

### 口径与仪器（三条新增）

①实体单元口径（P4299 构造性恒等→有效样本量=实体数）；②bf16 对消噪声边界（P4303 v1.1：守恒类门必须 f32 基准抽查，bf16 口径只登记——P4285 门在 glm 的通过属高信噪特例）；③replay 纪律（raw 先落盘+分析零 GPU 重放，P4303 实例：KeyError 崩溃零 GPU 损失）。

### 判决登记

P4297 GPROP_NOFLIP_NOAMP_RANDOK / P4299 VERT_ENTUNIT_EMIRROR_QSTABLE_RANDACT / P4300 LOO_0of3_TRUE_FAIL / P4301 AXIOM_TABLE_7_COMPLETED_1FULLCLOSED_2NOSPLIT_4OPEN_GAPS / P4302 GLMPROP_NOFLIP_AMP_RANDOK / P4303 QWRITE_L1MIXED_MODENOSPEC_NA。

### next

① qwen 全槽析因（GPU，AX2 qwen 格，普适层候选检验）② M2 最小性主检验（k@ε 三基线；输入含 P4303 平坦谱）③ gemma 写入侧（AX4 gemma 格 O）④ 类词槽 vs unembedding 行 cos（零 GPU 旧账）⑤ 盲预测③ qwen/gemma 构型 patch 双证移植 ⑥ 旧账维持。
