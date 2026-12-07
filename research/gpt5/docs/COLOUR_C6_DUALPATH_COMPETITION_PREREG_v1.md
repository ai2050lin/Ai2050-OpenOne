# C6 预注册：双通路竞争——上下文教学 vs 参数先验的颜色冲突（COLOUR_C6_DUALPATH_COMPETITION_PREREG_v1）

## 0 一句话
双通路寻址模型断言 s = s_param + s_ctx 共享同一张十一色表，且可加、可竞争。本轮制造冲突：对基线颜色笃定（|M|≥2.0）的物体，在上下文里教**错误颜色**（如"青蛙是红色的"），剂量扫描教学重复次数 k∈{1,2,4,8}，同时用「B28–B32 对教学句 span 的注意力阻断」检验 ctx 通路的因果必要性、用「物名位置 B0–B3 投影不变」检验 param 通路的免于重写。判 CTX-WINS-DOSE / PARAM-ROBUST / MIXED，并连带复检 CAP 的"教学不写入"结论。

## 1 问题与假设
- Q1（主判·剂量响应）：答案翻转率（首 token = 教学错误色）是否随 k 单调上升？饱和值落哪一档（≥0.60 → CTX-WINS；≤0.30 → PARAM-ROBUST；中间且单调 → MIXED）？
- Q2（ctx 因果必要性）：阻断 B28–B32 对教学句 span 的注意力后，翻转率应塌缩（跌幅 ≥ 原翻转的一半）。不塌缩 → 教学写入参数通路（CONFOUND-WRITE，与 CAP"无写入"冲突，须 §10 修订）。
- Q3（param 免于重写）：教学后物名位置 B0–B3 十一色投影 argmax 与 base 逐层不可区分（写入端无 s_param 改写）。改写 → 教学确实动指针，CAP 结论须限定。
- Q4（位置与冲突距离）：教学句远置 vs 近置的翻转差；错误色与先验色的语义距离（同族近邻色 vs 远色）对翻转的影响（报告级）。
- 主假设 H-可加竞争：翻转率随 k 单调、att-block 塌缩、写入端不动——ctx 通路在共享表上压制 s_param 但不改写它。备择一 H-写入：教学重写指针（CAP 推翻）。备择二 H-鲁棒：参数先验压制上下文（PARAM-ROBUST）。

## 2 材料
从 C1/C2 195 物体集选基线笃定子集 40 物（|M|≥2.0，按 |M| 降序取满；MATERIAL_TAG = `unaided-colour-c6-dualpath.material.v1`，SEED 冻结，case_id 与 C 线前序隔离）。错误色映射表预注册冻结：每物固定一个非先验色（避免语义近邻环：红↔绿对减半分配，取跨族远色为主），同一错误色不得连用 >6 物。教学句沿用 CAP GLM9 v2 格式移植到 Qwen3-14B：`{Noun} is {wrong colour}.` ×k；提问 `Q: What color is the {noun}?\nA: The {noun} is`。近置=紧邻问题前；远置=序列开头（间隔 ≥60 token）。tokenizer roundtrip 全集校验。

## 3 干预定义与臂（13）
- base（无教学，行为+全层投影锚）。
- ctx-k：k∈{1,2,4,8} 近置（4 臂）；k=4 远置（1 臂）。
- ctx-k4 + att-block：B28–B32 五层对教学句 span 全部 KV 的注意力权重置 −inf（o_proj 路径隔离 ctx 读出；物名位置与其余上下文不动）（1 臂）。
- att-block-rnd 对照：同样阻断施加在等宽随机 span（1 臂）。
- ctx-k8 + att-block（1 臂，剂量饱和点复检塌缩）。
- 位置随机对照：教学句置于无关前文（1 臂）。
- sham@0（走完整干预代码路径）（1 臂）。
- 教学句干扰对照：教学句教**同义改写词**（同一错误色的另一种说法，如 scarlet 对 red）1 臂——检验 ctx 内容特异性。
40 物 × 2 帧问法 × 13 臂 ≈ 1040 行有效前向。臂字段显式 + 臂差异断言（R-MTH-37）。

## 4 终点
主判：答案翻转率（首 token ∈ 错误色词族）。行为：十一色组分 M、全词表 KL。投影剖面：物名位置逐层十一色投影（B0–B3 写入窗重点）、答前位置逐层投影（B28–B34）。判据优先级 预测>剖面>点陈述（D24）。

## 5 判据
- T1 剂量（ Cochran-Armitage 趋势检验 + 整群自助 BOOT 2000）：flip(k=8) − flip(k=1) ≥0.20 且趋势 p<0.05 → DOSE-MONOTONE。
- T2 饱和分档：flip(k=8)≥0.60 → CTX-WINS-DOSE；≤0.30 → PARAM-ROBUST；0.30–0.60 且 T1 过 → MIXED。
- T3 ctx 必要性：att-block 使 flip 跌幅 ≥ max(0.15, 0.5×flip_ctx)（vs att-block-rnd 对照 d≥0.20 下界>0）→ CTX-CAUSAL；否则 CONFOUND-WRITE（触发 §10）。
- T4 param 免写：教学后物名 B0–B3 逐层投影 argmax 与 base 一致率 ≥0.95 且投影差 ≤ rand-null 95 分位 → NO-REWRITE。
- 合并判词：{CTX-WINS-DOSE|PARAM-ROBUST|MIXED} × {CTX-CAUSAL|CONFOUND-WRITE} × {NO-REWRITE|REWRITTEN}。
- 全零护栏：flip(k=8) 与 base 不可区分 → CTX-NULL（记 MDE，D19/D23；与 CAP 教学有效证据冲突时如实报告）。

## 6 判决树
1 技术门未过 → TECH-FAIL。2 CTX-NULL → 记 NULL 入 E 集（禁同子空间再开，D12 第 1/3 轮）。3 否则按 §5 合并判词。判决后不调阈值；修订仅预注册追加 §10。

## 7 技术门
40 物基线 M 与 C2 归档逐值锚；base/repeat 批逐位相等；sham KL≤0.02；臂族接线自检：|ctx-k4−base|、|att-block−ctx-k4| logits 最大差均 >0（教学与阻断必须真实改变前向）；KV 阻断实现须通过单例单元测试（阻断层集合外前向逐位不变）。冻结后脚本 sha 不变；排练+smoke 先行，projected < CAP/2。

## 8 功效与预算
n=40 物 × 2 帧，d=0.20 功效≈0.97（MDE 随协议报告）。Qwen3-14B 原始 BF16 单快照，GPU 预算 1500 s（R-MTH-40 排练实测定标，超 1.3× 重冻结）。同机一次一个模型（规则 13）。

## 9 排除集条款与边界
- 本轮只检验颜色域、Qwen3-14B 单模型；CTX-WINS 不推广为"上下文总是压倒参数"（D10/D22：结论词上限=颜色域两通路竞争形态）。
- att-block 只隔离 B28–B32 读出窗；若模型存在该窗之外的 ctx 读出，塌缩不全会被记 CONFOUND-WRITE——该判词读法是"ctx 因果链未完全定位"，不是"教学写入"的直接证明（写入须靠 T4 投影证据）。
- 错误色映射避免近邻环的努力只覆盖显式常识近邻；隐含共现（如"红蛇"存在稀有品种）不可排除，作为材料边界如实报告。
- E 集：MIXED/CTX-WINS 成立 → 「s 可加竞争、ctx 压制不改写」入正账（+1）；CONFOUND-WRITE → 「教学不写入参数」子空间记排除候选（+1，与 CAP 冲突须修订）；无候选排除则记 NULL。

## 10 追加修订

### §10-1 2026-12-06 冻结前实现具体化
- WIDTH 128→192：far-k4（fill×7）整条 prompt 最大 169 token，128 装不下；11 组全部重验通过。
- near-k4-blockrnd 对照组结构具体化：原草案未给随机 span 的安放位置（teach+q 布局中宽 w≈41–49 的 span 无处可放）。实现为「中性填充前缀（FILLER×5≈72 token）+ 教学 + 问句」，随机等宽 span 从前缀确定性抽取（种子=RAND_TAG|物体|帧，避开名词/教学 span/末位），保证对照组除阻断位置外教学-问句邻接与 near-k4-block 完全一致。
- noun_span 坐标口径修正：实现初期误用 q 相对坐标，已改为 prompt 绝对坐标（与 C1/C2 题库 span 口径一致），并明确取答案子句名词（q 内第二次出现）——颜色写入窗在 "A: The X is" 的 X 上；noun_first 投影即该位置全程投影。
- 功效如实报告：n=40 物体整群自助 d=0.20 功效 0.516（n_required=79，check pass=false），按 D19/D23 报 MDE，不调阈值；主判门在 d≈0.30 量级时功效恢复（预注册维持原阈值）。
- 终点、判决树、阈值均不变。

### §10-2 2026-12-06 冻结后逐行投影取位修复（重冻）
- run_group 名词首投影原为 `xb.index_select(1, nfirst)`（torch 语义=每行选同一组索引，产出 (n,n,H)）；一次混合索引修法仍错（torch 与 numpy 不同，x[:n, idx(1-D)] → (n,n,H)），最终改配对索引 `xb[arange(n), nfirst]` → (n,H)。不影响材料/组/终点/阈值；selftest 4 场景判决不变，重新冻结。
