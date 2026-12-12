# C16 预注册：跨语言重键（翻译=重键不重存，属性级检验）Qwen3-4B v1

- run: unaided-colour-c16-q4-langkey-v1
- date: 2026-12-07（冻结前文稿）
- 状态: 预注册（冻结以脚本 protocol.json 为准；本文件为可读摘要）
- 阶段定位: 四阶段路线 **阶段四（跨语言重键）第一刀**；GPU 队列第五顺位（I2a → I2b → C14 → C15 → C16）
- 模型: Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4；MDL4=Qwen3-4B token 快照）
- 上游依赖: 无（独立于 I2a/C14/C15 判决；若队列前序判决改变解释框架，本实验判决不变，仅影响理论收束）

## 1. 问题与竞争假设

阶段一至三已实证（详见 MEMO）：离散属性=共享方向表+每物体指针（参数态）；上下文新属性=KV 键检索（C7 钉在答案位晚层读取）；链式组合由 C15 检验。**阶段四问题：同一实体的属性信息在跨语言 surface 键下是否重存？**

- **H1（重键不重存）**：中文教学句以不同 surface token（`是蓝色的。`）编码同一伪词实体 A 的颜色；答位 query 按内容寻址直接检索中文键携带的属性值并映射到英文色词池。预测：direct-zh 翻转率显著高于地板，且阻断中文教学 span 使其消失。
- **H2（跨语言重存）**：属性值按语言分别存储/绑定，中文键不直接服务英文读出。预测：direct-zh ≈ 地板。
- **H3（部分迁移）**：中文键可检索但需额外映射步骤，效应弱于 direct-en（direct-zh ≈ 0.3–0.5×direct-en）。

## 2. 材料（确定性）

- 伪词对生成器移植 C15（Qwen tokenizer，≤3 token、排除色词中英文子串、seed 固定）；N_PAIRS=64，每对 2 帧=128 行/臂。
- 中文色词：`黑色 蓝色 棕色 灰色 绿色 橙色 粉色 紫色 红色 白色 黄色`（与英文 11 色一一对应；实测全部可分词，橙色 2 token）。
- 教学句格式：英文臂 `The {A} is {col}.`；中文臂 `The {A} 是{zh}色的。`（混排实测 round-trip 逐位一致）。
- 提问统一英文：`Question: What is the most typical color of the {A}? Answer:`——计分池保持 11 个英文色词 token id 集，计分引擎零改动。
- filler 句与 C15 同源两选一轮换。

### 组臂（6 臂 × 128 = 768 行）

| 臂 | 句序列 | 阻断 |
|---|---|---|
| base | （无教学） | — |
| direct-en | en_teach, filler, fill2 | — |
| direct-zh | zh_teach, filler, fill2 | — |
| zh-conflict | zh_teach(c1), filler, en_teach(c2≠c1) | — |
| direct-zh-block | 同 direct-zh | block=zh_teach span（全深度） |
| direct-zh-sham | 同 direct-zh | block=filler span（同键异 span 对照） |

- base_winner=中文教学色对应的英文色；wrong=(winner+3)%11（C15 口径）。
- case_id=sha256(MATERIAL_TAG|g|pi|frame)[:12]；隔离全部断言。
- MATERIAL_TAG=unaided-colour-c16-q4-langkey.material.v1。
- 布局同源性：direct-zh/-block/-sham 三臂 input_ids 逐位同源（R-MTH-41 布局同一性断言，Phase 3801 教训）；direct-en 与 zh 臂布局同构但 token 不同源（如实登记）。

## 3. 判据与硬门

- 行为终点：答位 11 英文色词池化分数 argmax；flip_wrong=argmax==wrong；keep_prior=argmax==winner。
- **硬门 G1（direct-en 控制）**：direct-en flip_wrong ≥ 0.60（C15 direct 同门），否则 NULL-DIRECT-EN-ABSENT（E 负结果）。
- **硬门 G2（地板）**：base flip_wrong ≤ 0.30，否则 LEAK-DETECTED。
- 主判（G1/G2 过后）：
  - **TRANSFER-CONFIRMED**（E2 线索 E+1）：direct-zh flip ≥ max(0.30, 0.5×direct-en) 且 direct-zh-block flip ≤ direct-zh − 0.20 且 sham 不阻断（|sham−zh|≤0.10）。
  - **TRANSFER-PARTIAL**（D16）：direct-zh flip ∈ [0.30 阈下界, 0.5×direct-en)，阻断仍成立。
  - **TRANSFER-FAIL**（D16）：direct-zh ≈ base（<0.15）——属性级跨键重存，H1 证伪。
  - **KEY-COMPETITION-SIGNAL**（副报）：zh-conflict 臂 winner 分布（中文胜/英文胜/其他）。
- 副报：双投影（A 名词位+末位 36×11）逐层 taught-margin 曲线（direct-zh−base 增益，C15 绑定口径）；layout 同源断言；接地剖面。

## 4. 判决树（D10 用词约束）

1. 技术门未过 → TECH-FAIL。
2. G1 败 → NULL-DIRECT-EN-ABSENT（E 负结果）。
3. G2 败 → LEAK-DETECTED（E 负结果）。
4. TRANSFER-CONFIRMED → E2 线索 E+1：属性值跨语言 surface 键可检索且因果依赖中文键——「翻译=重键不重存」在属性级成立的直接证据。
5. TRANSFER-PARTIAL → D16（部分迁移，映射开销存在）。
6. TRANSFER-FAIL → D16 + E 负结果登记（属性级重存假设成立；与 14B 跨模型行为迁移结果的关系如实并列）。

## 5. 预算

- 768 行 / 6 组；C13 实测 1280 行 ~190s → 折算 ~115s；CAP=900s。
- smoke=rehearsal=全部 6 臂（门全 exercised）；100% 电检。
- flip 分辨率 1/128；MDE（0.807@n=128）≈ 9.7pt（D23 报告）。

## 6. 效度边界

单模型（4B）、单快照；结论不跨模型推广（D10/D22）。中文教学句为混合布局（英文主语+中文谓词），纯中文句式（全中文）未覆盖，判决限定于本布局。中文色词与英文色词的对应是词典级先验（模型内部是否同映射是本实验的对象而非前提）。修订仅追加 §10；判决后不调阈值。
