# COLOUR_C18_GLM9_DEREF_PREREG_v1（解引用-再绑定 span×层联合定位）

冻结时间：2026-12-08 06:20（CST）。模型快照：GLM-4-9B BF16（kv_bf_glm9 层流引擎，40 层，与 C15/C16/E4a 同快照）。

## 1. 问题与竞争假设

C15（GLM）已判 CHAIN-RESOLVED-TEACH-DOMINANT（E2）：单跳指针链行为上由 KV 读取介导（blockT 全深度阻断砸回地板，share_T=0.8047），且名词位无预绑定分量（纯 H1，bind_gain=0.0096）。悬而未决的是**两跳复合的实现结构**——推理维度的第一个机制问题：

- **H-REBIND（解引用-再绑定循环）**：处理 rel2（"C 与 B 同色"）时，模型先从 teach KV 解引用出 B 的颜色，再把「C→颜色」作为**新 KV 条目**写在 rel2 的 C 名词位（或其 KV），ask 位读取该条目。预测：(a) teach span 的**早/中窗**阻断即显著杀伤 chain2（解引用发生在跳内而非答案位）；(b) rel2 的 C 名词位在某层带出现 taught 颜色方向信号（再绑定写穿）。
- **H-DIRECT（答案位直读）**：ask 位的 C 直接长程 attend 回 teach span（跳过中间再绑定）。预测：teach span 的**晚窗**阻断主导杀伤；rel2 C 位无颜色信号。
- **H-MIXED**：两路并存或分带混合。

注意：C15 的 H1（名词位无预绑定）测的是 **ask 位名词**；本实验的 rebind 探针测 **rel2 句内 C 名词位**（写穿位置），两者不矛盾——再绑定条目可以只存在于 KV（被 ask 读取）而不表现在 ask 位残差流几何中（双流解耦）。

## 2. 设计（9 臂 × 64 三元组 × 2 帧 = 1152 行）

| 臂 | 布局 | 作用 |
|---|---|---|
| base | 仅 ask C | 地板（1/11=0.091） |
| direct2 | teach(A)+filler+dirC(The C is c1)+ask C | 控制硬门 ≥0.60 |
| chain1 | teach(A)+filler+rel(B)+ask B | 单跳参照（对照 C15 chain=0.8906） |
| chain2 | teach(A)+filler+rel(B)+filler2+rel2(C)+ask C | **两跳主臂** |
| chain2-blockT | chain2 + teach span 全深度阻断 | 源剥夺天花板 |
| chain2-blockR2 | chain2 + rel2 span 全深度阻断 | C 条目读取天花板 |
| chain2-blockT-early | chain2 + teach span 仅 L0–13 | 解引用窗定位 |
| chain2-blockT-mid | chain2 + teach span 仅 L14–27 | 解引用窗定位 |
| chain2-blockT-late | chain2 + teach span 仅 L28–39 | 答案位直读窗定位 |

层带划分声明为架构先验（均匀三段 L0–13/14–27/28–39；GLM 读出峰位于 L23–27[e3r recall]、颜色读出 L28–32[C12]，带边界不按数据峰微调以免过拟合）。

## 3. 材料

64 伪词三元组 (A,B,C)（C15 gen_pseudowords 移植复用，GLM 分词器，排除色词子串、roundtrip、≤3 token、确定性 seed=2026120818）。句式：teach=`The {A} is {c1}.`；rel=`The {B} has the same color as the {A}.`；rel2=`The {C} has the same color as the {B}.`；dirC=`The {C} is {c1}.`；filler×2 同 C15；ask=`Question: What is the most typical color of the {X}? Answer:`。MATERIAL_TAG=unaided-colour-c18-glm9-deref.material.v1；case_id 含组标签全隔离。

**新增行字段 `rebind_span`**（被问名词在其 ask 前最近提及句中的 token 跨度，GLM BPE char-offset 定位 + 连续性断言）：chain2 族臂=rel2 内 C 名词；chain1=rel 内 B 名词；direct2=dirC 内 C 名词；base=ask 内 C 名词。noun_span 定义不变（ask 内被问名词）。

## 4. 终点与探针

- 行为终点：末位十一色池化 argmax==taught（逐行 acc）。
- 三位置投影（每臂 40 层 × 11 色全曲线，D25）：ask 名词位（noun_span）、末位、**rebind 位（rebind_span，新增）**。
- 副报剖面（D24，无硬门）：rebind 位 taught-margin 逐层曲线；rebind 增益 = chain2 与 direct2 的 rebind-margin 差在四段带（L0-9/10-19/20-29/30-39）中的峰值带均值；>0.05 → 再绑定写穿信号存在（H2-KV 剖面级）。

## 5. 门

- 技术门：roundtrip 1152/1152 逐位；每臂首包 repeat 逐位相等；teach 移动 logits（chain2 vs base 差>0）；全深度阻断臂 vs chain2 逐层投影差>0（R-MTH-41 family#frame 配对）；**窗口化阻断臂附加门：窗口起点前各层投影差恒等于 0（因果性）且窗口内最大差>0**。
- 基线硬门（R-MET-55 族）：direct2 ≥0.60；泄漏门 base ≤0.30。
- 复现门：chain1 ≥0.50（C15 GLM 同生成器判 0.8906；低于则判 CHAIN1-LOW 异常复检，禁解读 chain2）。

## 6. 判决分支（优先级序）

1. 技术门未过或泄漏触发 → TECH-FAIL / LEAK-DETECTED。
2. direct2 < 0.60 → NULL-CONTROL-ABSENT（E 集 NULL）。
3. chain1 < 0.50 → CHAIN1-LOW（异常复检；E 集 NULL）。
4. chain2 ≥ 0.50 且 (share_T>0.10 或 share_R2>0.10) → **CHAIN2-RESOLVED-\<LOC\>（E2 线索 E+1）**；LOC 子标签：deref-share_early=acc(chain2)−acc(blockT-early)，mid/late 同理；early≥0.10 且为三窗最大 → REBIND-EARLY；late≥0.10 且最大 → DIRECT-LATE；否则 MIXED-WINDOWS；rebind 增益副报并列。
5. chain2 ≥ 0.50 但两 share ≤0.10 → CHAIN2-DISTRIBUTED（D16）。
6. chain2 < 0.50 → **CHAIN2-NULL（E 负结果记账）**：单跳成立而两跳复合失败——再绑定环节缺失，推理维度负结果（修订阶段三路线）。

判决后不调阈值；修订仅预注册追加 §7。**止损**：CHAIN2-NULL 不重开同设计；转以 chain1×chain2 差值剖面（D16）入账后进入 P2。

## 7. E 集记账

CHAIN2-RESOLVED → E+1（两跳复合的 KV 读取介导 + 窗口定位）；CHAIN2-NULL → E 负结果记账（推理维度）；其余分支 NULL。

## 8. 功效与预算

n=128/臂；floor 0.091 vs 主门 0.50 binomial power>0.999；share MDE≈0.10（D19/D23 报告）。1152 行 GLM 层流估单段 ≤22 min；CAP=2400s。smoke=rehearsal=全部 9 臂（门全 exercised）。

## 9. 范围

伪词颜色域、GLM-4-9B 单快照（D10/D22）；层带为架构先验非数据峰；rebind 位投影是剖面不是因果（写穿不存在不否定 KV 级再绑定——双流解耦已证几何≠计算）；跨模型对照锚（报告非门）：C15 4B chain=0.984 / GLM chain=0.8906。
