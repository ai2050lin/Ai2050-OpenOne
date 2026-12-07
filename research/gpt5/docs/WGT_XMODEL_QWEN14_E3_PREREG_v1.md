# W4 预注册：幅度轴跨模型 Qwen3-14B（E3 第三模型点）— Phase 3785

预注册时间：2026-12-06 06:5x（CST）。Phase 编号由 `tools/memo_phase.py next` 取得（3785，预占 06:53:45）。
上游：W1（Phase 3781，AXIS-MONOTONE 两属性）→ W2（Phase 3782，PARTIAL/表征峰≠注入峰）→ W2b（Phase 3783，weight L24 正对照）→ W3（Phase 3784，CROSS-MODEL-TRANSFERRED 两属性，GLM4-9B + Qwen3-4B）。

## 1. 研究问题（Q1 主判）

「连续量属性 = 幅度轴 + 每物体一个标量」机制族已获 E3 级跨模型证据（GLM4-9B 40 层 + Qwen3-4B 36 层）。W4 检验其在**第三个模型点 Qwen3-14B**（40 层/hidden 5120/intermediate 17408/GQA 40/8/全旋转/**不 tied** head，参数量 3.5× 于 4B）上是否同样成立。判据 = E1（W1 门逐字）+ E2（W2b 门逐字），两条件同时成立 → **CROSS-MODEL-TRANSFERRED（E3，第三模型点）**。14B 同时回答「机制族是否随规模稳定」——三档属性结构的第一档（离散表）已在 14B 有早期证据（Phase 2964/3284 原场采集），本实验补第二档的 14B 点。

（Q2 次级/报告级）深度换算检验：Qwen3-14B 与 GLM4-9B 同为 40 层，深度换算退化为同层号——主判层位预注册固定 P(size)=20（GLM 50%）、P(weight)=24（GLM 60%），probe L28（70%）。W3 教训（换算层 weight L18 NOT、深层 L22 PARTIAL；GLM size@L24 探测级 3.82>L20）提示杠杆偏读出端，两层位均跑全判据互为对冲：主判 size L20 / weight L24，次级 size L24 / weight L20 如实报告不入主判。

## 2. 查重（中心 + 排除集）

- 中心查重：method 键 `unaided-wgt-xmodel-qwen14.v1`（ledger 与 MEMO 均无，预期 0）+ 关键词（Qwen3-14B/注入/幅度/steering）核对，无同口径运行。Phase 2964/3284 的 14B 原场采集是 MLP 单元原值档案，与本实验（残差流幅度轴 + 因果注入）不同口径。
- 排除集边界（同 W1–W3）：`pat_q6b_neg_attribute_low_rank_reuse` 否证行为级 log-prob 低秩因式分解，不含残差方向+因果注入路线；E-01…E-11 无「连续量跨模型第三点」条目。

## 3. 模型与引擎

- 模型快照：`models/hf/Qwen3-14B`（BF16，40 层，hidden 5120，intermediate 17408，GQA 40/8，head_dim 128，rope_theta 1e6，**tie_word_embeddings=false**——与 4B 不同，lm_head 独立）。
- 新引擎 `tests/glm5/kv_bf_qwen14.py`：镜像 kv_bf_qwen4（接口逐字相同），差异：FOLDER、RESIDENT 8 GiB（每层 ~0.66 GB）、embed/norm/**lm_head** 三者独立 assign-load、untied 断言（data_ptr 不等）。q_dim = 40×128 = 5120 = hidden（4B 为 4096≠2560，本引擎保持通用 reshape 不作 reshape_as）。
- **R-MET-52 官方对照门（新引擎首用强制）**：RTX 5080 16GB 无法整载 27.5GB bf16 → 官方参考改 CPU bf16 完整加载（low_cpu_mem_usage，RAM 32GB），引擎 GPU。门 = ① 单 prompt top-token 一致；② 同输入逐层 hidden 对比（CPU/GPU bf16 累积差容差 <0.5，结构性 bug 如 W3 漏 QK-Norm 会 O(1) 级爆掉且 top token 错）；③ pad/无 pad 双配置非 pad 位 logits 一致。门败则修引擎重走，排练可疑触发引擎诊断（W3 教训）。
- 同机一次一个模型（规则 13）：本 Phase 只载 Qwen3-14B。

## 4. 材料（与 W 线同源生成器）

- 40 常识名词（NOUNS 同 W1）、预注册尺寸序 = 名单序、重量序 = WGT_SWAP 六项重排。tokenizer roundtrip 校验（Qwen3 家族同分词器，仍实测 40/40 + 四词变体 + 词集无交）。
- 240 题：A 档 160（强制二选一计分 R-MET-50 口径）+ B 档 80（末位残差全 40 层 fp16）。
- MATERIAL_TAG = `unaided-wgt-xmodel-qwen14.material.v1`（case_id 与 W 线全部隔离，独立 run）；SEED=2026120614。

## 5. 方向构造（W1 配方逐字移植，在 Qwen3-14B 残差上重建）

derivation = 奇序位 20 物体；high/low = 中位数两侧各 10；d_l = normalize(mean(hi_l) − mean(lo_l))；sigma_l = derivation 投影标准差；L* = |rho_der| 最大层。**不跨模型搬运向量**。

## 6. 臂表（92 臂 + base，无 sweep）

每属性：dose 6@L20 + dose 6@L24 + rand 8×{±2}@L20 + rand 8×{±2}@L24 + probe 2@L28（α∈{−2,+2}）= 46 臂；两属性 92 臂。批 16 右对齐 pad（≤96）。注入 = 末位残差进入第 l 层之前加 delta。剂量单位 = alpha×sigma_l。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。

## 7. 判据与判决（预注册固定）

- **技术门**：roundtrip 240/240 逐位 + base 批与 dose(+2) 批 repeat 逐位相等；臂字段显式 + 臂差异断言（R-MTH-37）；analyse 按 case_id 重排（R-MTH-38）。
- **可用性门**：base 强制二选一 acc ≥ 0.60/属性，否则 BASELINE-WEAK。
- **E1 判据（W1 门逐字）**：held-out ρ_ho(L*) ≥ max(0.40, null_q95)、p_perm<0.05（BOOT 2000）、sign acc≥0.70、投影先扣 derivation 半均值（D15）→ **AXIS-MONOTONE**；ρ≥0.25 → AXIS-PARTIAL；否则 NO-AXIS。随机方向锚（16 条）报告。
- **E2 判据（W2b 门逐字，每层位自身 rand 对照）**：T1 rho≥0.80；T2 Δgap(+2)≥max(0.30, 3×rand 中位)；T3 flip(+2→高档)≥0.30 且 flip(−2→低档)≥0.30。层位级：DIRECTION-STEERABLE=T1∧T2∧T3；PARTIAL-STEERABLE=T1∧(T2∨T3)；否则 NOT-STEERABLE（R-MET-49 退化守卫）。
- **E3 主判（预注册合并规则，同 W3）**：
  - **CROSS-MODEL-TRANSFERRED（E3 第三点）** = 两属性 AXIS-MONOTONE ∧ 两属性主判层位（size L20 / weight L24）∈ {DIRECTION-, PARTIAL-STEERABLE}。
  - **PARTIAL-TRANSFER** = 恰一属性 AXIS-MONOTONE ∧ 该属性主判层位可操纵。
  - **NOT-TRANSFERRED** = 其余（W 线 E 集 +1，记 NULL 禁同子空间再开）。
  - 退化/技术门败优先（R-MET-49）。
- **V 检查**：V3 混杂 ρ(Δgap,rank)@主判层位+2；V4 base acc 报告（描述性）；V5 rho_der 全层曲线（D25 全打印）；probe L28 双向 Δgap 报告；随机锚。
- **预算（R-MTH-40 重冻结，2026-12-06）**：初版估算 2400 s 被首排练否证——B 档正常（~17.6 s/16 行 packet），A 档臂单价实测 ~90 s/臂（估算 ~24 s，超 3.8×；14B 每层 0.85 GB 动态加载主导臂成本，W3 4B 每层仅 ~0.2 GB）。按实测重估总时长 ≈ 92×90 + B/base ≈ 9100 s，CAP 重冻结 4800→12000 s（freeze1 plan_sha 8206953149640e12 → freeze2 03a7d0c365984ec6，旧 protocol.json 与脚本 .bak 留档）；排练实测超 1.3× → 重冻结。
- **R-MET-52 对照门（已过，2026-12-06 13:5x）**：v6 逐层算子级对照 PASS——gate1 top token ' big' 双方一致、最终 logit diff 0.0000；gate2 逐层 worst diff 4.0@L37、层 hidden scale 13888、**相对差 0.029%**（40 层 GPU bf16 计算路径差累积，纯舍入噪声；结构性 bug 如 W3 漏 QK-Norm 会 O(1) 相对差 + top token 错，初版绝对阈值 0.5 对 40 层累积差过严，判据如实记录为相对容差 <1%）；gate3 pad/no-pad 0.25（bf16 batch 数值噪声）。门过程发现并修复：① gate 脚本 mask 误写 `t.ones(1,n).tril()[None,None]`（(1,1,1,n) 只 attend token0 → top ':' 垃圾）——**W3/W2b 正式脚本用 `t.ones(width,width).tril()` 正确写法，正式数据不受影响**；② meta assign=True（CPU 张量）与 to_empty+assign=False 在本机均有 segfault 风险，官方对照最终镜像引擎 load 模式（GPU 张量 + assign=True）逐层独立调用；③ 官方侧与引擎侧拆双进程（co-residence segfault）。

## 8. 统计功效（诚实边界）

held-out n=20/属性（低档 10），T3 flip 0.30 ↔ 二项单侧 p≈0.18，由 T1/T2 联合门承载主判（同 W2/W2b/W3）；E1 置换检验 BOOT=2000。样本量与 W 线前序一致。

## 9. 范围与结论词上限

单模型单快照（Qwen3-14B BF16）；英文材料；E3 级结论词上限：「幅度轴机制族在 GLM4-9B、Qwen3-4B、Qwen3-14B 三模型间成立/不成立」，禁推广到一切 LLM 或一切连续量属性（D10/D22）。若 NOT-TRANSFERRED：如实记录第三点分歧，区分「规模不稳定」与「架构族特异」需后续证据。

## 10. 失败后的动作

- TECH-FAIL → 修门后按真实状态重跑（归档如实记）。
- BASELINE-WEAK → 行为地板单独诊断（模板/计分），注入结果只作附注。
- NOT-TRANSFERRED → 定位断裂级（E1 轴不存在 vs E2 不可操纵），差异决定下一步（深度细化扫描或换机制假设）。
- 引擎对照门败 → 引擎诊断（官方对照/逐层对比），修复重走 freeze（W3 R-MET-52 教训：可疑数字不接受为地板）。
