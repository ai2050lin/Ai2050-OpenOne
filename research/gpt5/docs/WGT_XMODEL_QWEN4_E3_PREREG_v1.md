# W3 预注册：幅度轴跨模型 Qwen3-4B（E3 跨模型迁移）— Phase 3784

预注册时间：2026-12-06 05:2x（CST）。Phase 编号由 `tools/memo_phase.py next` 取得（3784，预占 05:19:11）。
上游：W1（Phase 3781，AXIS-MONOTONE 两属性，run-zksk6hi1）→ W2（Phase 3782，PARTIAL/表征峰≠注入峰，run-6rr8lbrw）→ W2b（Phase 3783，weight L24 正对照 PARTIAL-STEERABLE，run-e8w1tqt9，W3 注入靶定 weight L24 / size L20）。

## 1. 研究问题（Q1 主判）

GLM4-9B 上已证的「连续量属性 = 幅度轴 + 每物体一个标量」机制族（E1 剖面 + E2 干预），在**架构不同的第二个模型 Qwen3-4B**（36 层/hidden 2560/GQA 32/8/全旋转/tied head，vs GLM 40 层/4096/GQA 32/2/半旋转）上是否同样成立？判据 = E1（held-out 排序幅度轴存在）+ E2（换算深度处注入因果可控）。两条件同时成立才判 **CROSS-MODEL-TRANSFERRED（E3）**。

（Q2 次级/报告级）深度换算预测检验：W 线主判层位按深度比例映射 GLM 40L → Qwen 36L（GLM L20=50% → Qwen L18；GLM L24=60% → Qwen L21.6→最近 L22）。两层位均跑完整判据，主判层位预注册固定 P(size)=18、P(weight)=22，次级层位同规格作换算风险对冲。另设 L28（78%，读出端）探测级 α∈{−2,+2}。

## 2. 查重（中心 + 排除集）

- 中心查重：method 键 `unaided-wgt-xmodel-qwen4.v1`（预期 0）+ 关键词（注入/幅度/重量/steering/Qwen）逐条核对，无同口径运行。
- 排除集边界（同 W1/W2/W2b）：`pat_q6b_neg_attribute_low_rank_reuse` 否证的是**行为级 log-prob 矩阵的低秩因式分解**，明文除外残差几何路线；本实验测残差流方向 + held-out 预测 + 因果注入，不在其否证范围。
- E 线排除集 E-01…E-11 逐条核对：无「连续量属性跨模型」已测条目。

## 3. 模型与引擎

- 模型快照：`models/hf/qwen3-4b`（BF16，36 层，hidden 2560，intermediate 9728，GQA 32/8，head_dim 128，rope_theta 1e6，**tied word embeddings**）。
- 新引擎 `tests/glm5/kv_bf_qwen4.py`：逐块流式加载（RESIDENT 5 GiB），接口镜像 kv_bf_glm9（t/tok/block/rope/qkv/attention/logits/close）；差异点：RMSNorm、无 qkv bias、全旋转、tied lm_head（assign-load 后 tie_weights 重链 + data_ptr 断言）、sdpa GQA 复用模块分组。
- 同机一次一个模型（规则 13）：本 Phase 只载 Qwen3-4B。

## 4. 材料（与 W 线同源生成器）

- 40 常识名词（NOUNS 同 W1）、预注册尺寸序 = 名单序（1=最小）、重量序 = 尺寸序经 WGT_SWAP 六项重排（dolphin/moose/bear/shark/giraffe/hippo）。tokenizer roundtrip 校验（Qwen tokenizer 已预核：40/40 过、四词变体齐、词集无交）。
- 240 题：A 档 160（`Q: Is a/an {noun} {w1} or {w2}?\nA: {Art} {noun} is`，双形容词序各半，强制二选一计分 R-MET-50 口径）；B 档 80（`The {attr} of a/an {noun} is`，抓末位残差全 36 层 fp16）。
- MATERIAL_TAG = `unaided-wgt-xmodel.material.v1`（case_id 与 W 线全部隔离）；SEED=2026120604。

## 5. 方向构造（W1 配方逐字移植，在 Qwen 残差上重建）

derivation = 奇序位 20 物体；high/low = derivation 中位数两侧各 10；d_l = normalize(mean(hi_l) − mean(lo_l))；sigma_l = derivation 投影标准差；L* = |rho_der| 最大层。**不跨模型搬运 GLM 方向向量**（坐标系不同构）——被检验的是机制族，不是向量。

## 6. 臂表（92 臂 + base，无 sweep）

每属性：dose 6@L18 + dose 6@L22 + rand 8×{±2}@L18 + rand 8×{±2}@L22 + probe 2@L28（α∈{−2,+2}）= 46 臂；两属性 92 臂。批 16 右对齐 pad（≤96）。注入 = 末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。剂量单位 = alpha×sigma_l。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。

## 7. 判据与判决（预注册固定）

- **技术门**：roundtrip 240/240 逐位 + base 批与 dose(+2) 批 repeat 逐位相等；臂字段显式 + 臂差异断言（R-MTH-37）；analyse 按 case_id 重排（R-MTH-38）。
- **可用性门**：base 强制二选一 acc ≥ 0.60/属性，否则 BASELINE-WEAK（注入结果只作线索附注）。
- **E1 判据（W1 门逐字）**：held-out ρ_ho(L*) ≥ max(0.40, null_q95)、p_perm<0.05（BOOT 2000）、sign acc≥0.70、投影先扣 derivation 半均值（D15）→ **AXIS-MONOTONE**；ρ≥0.25 门为 AXIS-PARTIAL；否则 NO-AXIS。随机方向锚（16 条）报告。
- **E2 判据（W2b 门逐字，每层位自身 rand 对照）**：T1 rho≥0.80；T2 Δgap(+2)≥max(0.30, 3×rand 中位)；T3 flip(+2→高档)≥0.30 且 flip(−2→低档)≥0.30。层位级：DIRECTION-STEERABLE=T1∧T2∧T3；PARTIAL-STEERABLE=T1∧(T2∨T3)；否则 NOT-STEERABLE（R-MET-49 退化守卫）。
- **E3 主判（预注册合并规则）**：
  - **CROSS-MODEL-TRANSFERRED（E3）** = 两属性 AXIS-MONOTONE ∧ 两属性主判层位 ∈ {DIRECTION-, PARTIAL-STEERABLE}。
  - **PARTIAL-TRANSFER** = 恰一属性 AXIS-MONOTONE ∧ 该属性主判层位可操纵（其余档如实降格）。
  - **NOT-TRANSFERRED** = 其余（W 线 E 集 +1，禁同子空间再开前先记 NULL）。
  - 退化/技术门败优先（R-MET-49）。
- **V 检查**：V3 混杂 ρ(Δgap,rank)@主判层位+2（held-out）；V4 base acc 报告（Qwen vs GLM 仅描述性，无门——跨模型不设等值假设）；V5 rho_der 全层曲线（D25 全打印）；随机锚。
- **预算**：估算 GPU 2400 s（92 臂×80 行 + base 160 行 + B 档 80 行；臂单价按 W2b GLM9B 实测 12.8 s/arm × 参数比 ~0.5 ≈ 6.5 s/arm，R-MTH-40 估算仅供排练对照）；CAP 4000 s；排练实测超估算 1.3× → 重冻结（R-MTH-40）。

## 8. 统计功效（诚实边界）

held-out n=20/属性（低档 10）：T3 flip 0.30 ↔ 二项单侧 p≈0.18，由 T1/T2 联合门承载主判（同 W2/W2b）；E1 置换检验 BOOT=2000。样本量与 W 线前序一致，结论以联合门为准。

## 9. 范围与结论词上限

单模型单快照（Qwen3-4B BF16）；英文材料；E3 级结论词上限：「幅度轴机制族在两模型（GLM4-9B、Qwen3-4B）间跨模型成立/不成立」，禁止推广到一切 LLM 或一切连续量属性（D10/D22）。Q6-B 边界同前。若 NOT-TRANSFERRED：如实记录两模型机制族分歧，W 线 E 集 +1。

## 10. 失败后的动作

- TECH-FAIL → 修门后按真实状态重跑（归档如实记）。
- BASELINE-WEAK → 行为地板问题单独诊断（模板/计分），注入结果只作附注。
- NOT-TRANSFERRED → 检查 E1 与 E2 哪一级断裂（轴存在但不可操纵 / 轴不存在），差异决定下一步（14B 复测或换机制假设）。
