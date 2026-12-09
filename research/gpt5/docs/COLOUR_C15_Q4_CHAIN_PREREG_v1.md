# COLOUR_C15_Q4_CHAIN_PREREG_v1

## 0. 登记

- 方法键：`unaided-colour-c15-q4-chain.v1`
- 模型：Qwen3-4B（BF16，单快照，引擎 kv_bf_qwen4 继承 C13/C14 acquisition）
- 日期：2026-12-07（冻结前预注册；中心恢复后执行，队列 I2a → I2b → C14 → C15）
- 关联：阶段三「指针链」第一刀（Phase 3794/3796 路线）；C7（单跳检索因果 L28–32）→ C13/C14（读取分布与双位置）→ 本轮（复合检索）

## 1. 问题与假设

C7 已证单跳上下文检索的因果通路（答位读教学句，L28–32）。阶段三的问题是**多跳复合是否以「解引用-再绑定」循环实现**。两个竞争假设：

- **H1 运行时解引用**：答位 query 先读关系句（"B has the same color as A"）获得指针，再（同一次或接力）读 A 的教学句取色；链不预先写入 B 的表征。
- **H2 预绑定**：关系句在 B 的名词位把 A 的颜色绑定写入 B 的残差表征；答位只需读 B。

两者可分离：H1 预测阻断**第一跳教学句**（teach-A span）的 keys 最伤；H2 预测阻断**关系句**（relation span）最伤，且 B 名词位出现 taught 色投影抬升（链）而 direct 对照同位无差异来源不同。

## 2. 材料（确定性生成，Qwen3-4B tokenizer）

- 64 个伪词对 (A,B)（生成器：CAP gen_pseudowords 移植到 Qwen tokenizer；排除含色词子串；≤4 token；确定性 seed）
- 每对指定 taught 色（rng 确定性）；行为正确答案 = taught 色
- 句式（自然语言，CAP 教学格式 + C13 问句收尾风格）：
  - teach: `The {A} is {color}.`
  - rel: `The {B} has the same color as the {A}.`
  - dir: `The {B} is {color}.`
  - filler: 固定中性句（C13 FILLER 同源）
  - ask: `\n\nThe {B} is`（末位预测色 token；B 名词 span = ask 中 B 的 token 段，兼作第二读出位）
- 8 臂 × 64 对 × 2 帧 = 1024 行；WIDTH 192 内；case_id 含组标签全隔离

| 臂 | 布局 | block_span（全深度 L0–35） |
| --- | --- | --- |
| base | ask | — |
| direct | teach + filler + dir + ask | — |
| chain | teach + filler + rel + ask | — |
| chain-rev | rel + filler + teach + ask | — |
| chain-distract | teach + 3 fillers + rel + ask | — |
| chain-blockT | =chain | teach span keys |
| chain-blockR | =chain | rel span keys |
| chain-blockRnd | =chain | filler span keys（sham，同机制 R-MET-56 家族） |

## 3. 端点与技术门

- 行为：末位 11 色池化 logits argmax == taught（逐行）
- 双投影：B-ask-名词位 + 末位，36 层 × 11 色（margin = taught − max-other）
- 技术门：roundtrip 逐位；首包 repeat 前向逐位相等；各 block 臂 vs chain 全深度投影差 >0（阻断真实发生）；rnd 臂同断言（同掩码机制对照）
- 基线硬门（R-MET-55 族）：direct acc ≥ 0.60，否则 NULL-CONTROL-ABSENT（直接教学控制失败，禁继续解读）
- 泄漏门：base 臂 acc ≤ 0.30（地板 1/11≈0.091；超出=材料泄漏或计分伪影 → TECH-FAIL）
- 复制锚：chain-distract 与 chain 同材料结构、不同 filler 数：|acc(distract)−acc(chain)| 不设硬门，副报（CAP 已证抗干扰）

## 4. 主判（可证伪）

- **CHAIN-RESOLVED（E2 线索，E+1）**：chain acc ≥ 0.50 且 (share_T > 0.10 或 share_R > 0.10)，其中 share_X = acc(chain) − acc(chain-blockX)。子标签：share_R ≥ share_T → **REL-MEDIATED**（链经关系句读取运行）；share_T > share_R + 0.05 → **TEACH-DOMINANT**（答位直接解引用第一跳）。绑定副报：B 名词位 taught-margin(chain) − margin(direct) > 0.05 → 预绑定分量存在（H2 混合）。
- **CHAIN-DISTRIBUTED（D16）**：chain acc ≥ 0.50 但两 share ≤ 0.10（全深度阻断都不伤 → 读取分布超出现有 span 级探针；升 span×层联合扫描为后续）。
- **CHAIN-NULL（E 负结果记账）**：chain acc < 0.50 且 direct ≥ 0.60——**组合失败**：单跳检索已证而两跳不成立，直接证伪朴素「指针链」假设（理论级信号，向上修订阶段三路线）。
- **NULL-CONTROL-ABSENT** / **TECH-FAIL** 如 §3。

## 5. 功效

n=128/臂。floor 0.091 vs 0.50 检验 power>0.999；share MDE≈0.10（单侧 α=0.05，σ_binom≈0.044）→ 报告（D19/D23）。预算：1024 行 × 全深度双投影 ≈ C13 1280 行同量级，CAP≈2400s；CAP=2400s。

## 6. 效度边界

单模型（4B）单快照；伪词域不推广到真实物体先验域（D10/D22）。全深度 span 阻断是天花板探针，不定位层（后续 span×层联合扫描）。rel 句含 A 的第二次出现：blockR 同时移除「关系线索」与「A 的上下文第二键」——解读 REL-MEDIATED 时须并列此混淆（副报 arm chain-blockA2 可在后续轮加）。伪词对间键相似度未测：若伪词间键碰撞，chain-distract 会放大衰减（CAP 实证抗干扰背书）。
本预注册修订仅可追加于 §7；判决后不调阈值。

## 7. 修订追加区

（冻结后仅追加）
