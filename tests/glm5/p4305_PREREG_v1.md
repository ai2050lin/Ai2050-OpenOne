# P4305 PREREG v1 — QWEN 全槽析因（P4284 口径跨模型移植）

冻结时间: 2026-12-16 11:12 (CST)
作者: WorkBuddy agent（glm5 线，用户驱动队列）
父相: P4284（glm ELEMFACT）、P4301（AXIOM 表 AX2 加性组合 qwen 格=OPEN）、
      P4303（qwen 写入端=平坦谱形态分化）
装置来源: tests/glm5/p4284_element_factorial.py（判决与口径逐字移植）

## 1. 目的与命题

AX2（加性组合）现役存在性向量 [C,O,O]——qwen 格 OPEN。P4284 在 glm 上
以全因子网格 {量词}x{实体}x{系词}x{类词}=4x13x4x4=832 句建立
「槽位方差账本」（主效应/六对交互/残差），判决 ELEMFACT_*（GLM 判决以
report_main.json 现值为准）。本相把同一冻结口径移植到 qwen3-14B：

命题 Q（可证伪）：qwen 全槽状态场与 glm 同属加性主体结构（主效应主导），
或呈不同结构（交互主导/混合）。两分支均合法，判决命名区分。

## 2. 材料（与 P4284 逐字相同）

- 句式 '{q}{e}{c}{k}'；QUANT=['一个','两只','三把','一副']；
  COPULA=['是','属于','叫做','作为']；CLASSW=['一种','水果','动物','家电']；
  ENTITIES=P45.HIER 13 类各取首实体。832 句 roundtrip 断言（qwen tokenizer）。
- 轴映射（预注册，冻结不变）：水果→(cls,水果)、动物→(dom,动物)、
  家电→(dom,人工物)；qwen bundle 轴键已核实存在（cls 13 键/dom 5 键）。
- 捕获：全 40 层末列 f32（qwen hidden 4096；states (40,832,4096)≈545MB）。

## 3. 分析与门（P4284 冻结口径逐字移植）

- A1 主效应=token 等长配对差均值（跨界对排除计数）；方向集=SVD 主方向+eff dim。
- A2 带 LEDGER（early 0-16/mid 17-29/late 30-39）全网格能量账本；守恒门 5e-5。
- A3 交互检验=残差全格重分配置换零假设 2000 次（seed 4305），q999；
  METHOD DEVIATION 说明随 P4284 原文移植（置换不变性的解析修正）。
- A4 加性恢复=残差占比。
- A5 轴对齐=类词主效应 vs 映射轴 per-layer cos，晚带中位数；门 0.5。
- G-ANCHOR：qwen angle 矩阵 vs angle_D_qwen.npy bit 复现 ±1e-6，失败即中止。
- G-A0：重复捕获 bit 级 dev=0。
- G-INTERACT（≥1 对 q999 且 ≥10% 能量→GEAR_DETECTED else ADDITIVE_FIELD）；
  G-QE（qe 交互占比 > qk）；G-AXIS（中位 cos ≥0.5→CONTINUITY）。
- 带结构标签固定规则：交互占比≥0.4→INTERACTION_HEAVY；主效应≥0.6→DOMINANT；
  否则 MIXED。
- 判决: QELEM_{struct}_GEARS{N}_AXIS_{CONTINUITY|DIVERGENCE}，全分支合法。

## 4. qwen 移植特定风险（预注册）

- qwen 分词长度分布与 glm 不同→A1 等长配对排除率可能上升；排除率如实登记，
  n_pairs≥832/4 保底才有效（每 cell 至少一对）。
- 中文短句在 qwen tokenizer 下 roundtrip 失败→material_check 断言中止。
- states 内存 545MB + res_all 同尺寸 + mains/ints → 分析段峰值 ~2GB RAM，
  与 P4284 glm（4096 宽）相同规模，无溢出风险。
- P4303 教训：main 崩溃风险段（分析）在 states 落盘之后执行——
  先落盘纪律（states_qwen.npz 先存再分析）内置，重放不需要 GPU。

## 5. 资源

qwen3-14B GPU 串行（832 句×40 层单前向，估计 25-40min）；≤3h 直接跑。
执行路径: tests/glm5/p4305_qelem_factorial.py；
结果: tests/glm5/result/p4305_qelem_factorial/。
