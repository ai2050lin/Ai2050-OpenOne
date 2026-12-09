# C17 预注册：主谓一致吸引子（语法特征=线索检索检验）Qwen3-4B v1

- run: unaided-colour-c17-q4-agreement-v1
- date: 2026-12-07（冻结前文稿）
- 状态: 预注册（冻结以脚本 protocol.json 为准）
- 阶段定位: **语法系统机制第一刀**（语义/存储=三档形态已证；推理=C15 指针链就绪；语法=本实验）；GPU 队列第六顺位
- 模型: Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）

## 1. 问题与假设

自定义指令的三大能力维度中，知识网络（三档存储形态）、推理（C15 指针链）已有实验覆盖，**语法系统尚未触及**。主谓一致吸引子（agreement attraction）是心理语言学的经典现象（Wagers, Lau & Phillips 2009 的线索检索假说）：

> "The owner of the cabins **is**..."（语法）——尽管邻近名词 cabins 是复数，正确的动词数仍由远距离主语 owner 决定。当 attractor 是复数时，模型/人类都会产生"are"错误——错误率上升。

**竞争假设**：

- **H1（线索检索）**：答位 query 按内容寻址检索句中名词的数特征；attractor 复数时其 KV 键携带的"复数"特征被错误检索 → 吸引错误。预测：**阻断 attractor span 的 keys 使吸引错误消失**，阻断 head span 使正确率崩塌（数特征无来源）。
- **H2（非检索）**：一致计算由局部句法解析完成，不依赖答位对名词 keys 的检索。预测：阻断 attractor 不消除吸引错误。

**理论意义**：H1 成立则**语法特征计算与语义属性绑定（C7/C15）共用同一内容寻址检索算子**——语义/语法两大维度统一进"条件化齿轮组"的读取端机制，是从"属性怎么存"到"语法怎么跑"的关键一步。

## 2. 材料（确定性）

- 51 个合格规则名词（实测筛选：det+复数恰好 2 token，保证 blockA/sham 等长），head=NOUNS[i]、attractor=NOUNS[(i+7)%51]。
- 句框（frame 变体=时态泛化）：frame0 现在时 `According to the inventory, the {head} of the {attr}` → 下一 token 计分；frame1 过去时 `According to the records from last year, the {head} of the {attr}`。
- 计分池 K=4：`[' is',' are',' was',' were']`（实测全部单 token）；provisional_spec 的单 token 查表零改动。
- 行级 win/wrong：sg-head 组 frame0 win=is/wrong=are，frame1 win=was/wrong=were；head-pl 组 frame0 win=are/wrong=is，frame1 win=were/wrong=was。

### 组臂（6 臂 × 51 名词 × 2 帧 = 612 行）

| 臂 | 句式 | 阻断 | 作用 |
|---|---|---|---|
| attr-sg | head sg + attractor sg | — | 基线硬门 G1（语法先验） |
| attr-pl | head sg + attractor **pl** | — | 主臂：吸引错误率上升 |
| attr-pl-blockA | 同 attr-pl | attractor span（det+名词，2 token） | 因果主判 |
| attr-pl-blockH | 同 attr-pl | head 名词 span（1 token） | 对照：数特征来源崩塌 |
| attr-pl-sham | 同 attr-pl | PP 虚词 span（`of the`，2 token） | 同位等长无数特征对照 |
| head-pl | head **pl** + attractor sg | — | 方向性泛化硬门 G2 |

- 全部 attr-pl 系臂 input_ids 逐位同源（R-MTH-41 布局同一性断言）。
- MATERIAL_TAG=unaided-colour-c17-q4-agreement.material.v1。

## 3. 判据与硬门

- 行为终点：答位 4 动词池化 argmax；wrong_rate(arm)=P(argmax==wrong)。
- **G1**：attr-sg win_rate ≥0.60（语法先验存在）。
- **G2**：head-pl win_rate ≥0.60（head 数特征决定方向）。
- 主判：gap=wrong_rate(attr-pl)−wrong_rate(attr-sg)。
  - gap <0.05 → **NO-ATTRACTION**（E 负结果，与经典效应矛盾需复查）
  - gap ≥0.15 且 gap_blockA=wrong_rate(blockA)−wrong_rate(attr-sg) ≤0.05 且 gap_sham ≥0.5×gap → **AGREEMENT-CUE-RETRIEVAL**（E2 线索 E+1）
  - 0.05<gap_blockA<0.5×gap → **AGREEMENT-PARTIAL-RETRIEVAL**（D16）
  - gap_blockA ≥0.5×gap → **AGREEMENT-NOT-RETRIEVAL**（D16，H1 证伪）
  - 0.05≤gap<0.15 → WEAK-ATTRACTION（D16）
- 副报：blockH win_rate（预期 <0.35 崩塌对照）；head 名词位 win−wrong 双向边际逐层曲线（K=4 方向 lens，数特征轨迹）。

## 4. 判决树（D10 用词约束）

1. 技术门未过 → TECH-FAIL。
2. G1 败 → NULL-BASELINE-ABSENT（E 负结果）。
3. G2 败 → NULL-HEAD-PL（D16）。
4. AGREEMENT-CUE-RETRIEVAL → E2 线索 E+1：语法特征计算与属性绑定共用内容寻址检索算子。
5. PARTIAL/NOT-RETRIEVAL/WEAK → D16（不占 E 名额）。
6. NO-ATTRACTION → E 负结果记账（吸引效应缺失，复查材料与计分）。

## 5. 预算

- 612 行 / 6 组；折算 ~90s；CAP=900s。smoke=rehearsal=全部 6 臂。
- gap MDE≈0.11@n=102（D23 报告）。

## 6. 效度边界

单模型（4B）；结论不跨模型推广（D10/D22）。sham（`of the`）与 attractor span 长度相等但语法角色不同（虚词 vs 实词），如实登记；全深度阻断是天花板探针不定位层。名词均为规则复数、具体可数——结论限定于该子域。计分池含 was/were 而时态由句框诱发，frame0/1 的池间竞争如实登记。修订仅追加 §10；判决后不调阈值。
