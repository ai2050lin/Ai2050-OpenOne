# COLOUR B4 预注册：全新材料确认轮（量具修正 + 新物体 + 新问法）v1

- 冻结时间：2026-12-05 02:10（CST）
- 前置记录：Phase 3766（B 步 PARTIAL-CAUSAL）、Phase 3767（B2 TECH-FAIL·正对照）、Phase 3768（B3 TECH-FAIL·正对照·供体）
- 方法标识：`unaided-colour-b4-newmaterial-confirm.v1`
- 结果目录：`tests/gpt5/result/unaided_colour_b4_confirm_v1/`
- 脚本：`tests/gpt5/unaided_colour_b4_new_material_confirm.py`

## 0 一句话

B3 的科学读数全部被两个判据侧缺陷打断（零方差无定义、头检验符号写反），且主检验同批数据已开封。本轮按 Phase 3768 §8 预注册执行 B4：**判据修正（零方差护栏、头检验双侧并写明期望符号、自检含退化用例）+ 材料全部换新（全新物体 178 个 + 新问法模板 175 个，与此前所有颜色题族名词不相交）**；干预臂、终点、阈值一律不变。老层位（OLD 390 题）逐位复用归档输入，作为技术锚与供体正对照的可解释性基准。

## 1 判据修正（本轮与 B3 的全部差异，仅此三处 + 材料）

### 1.1 量具零方差护栏（修正 B3 TECH-FAIL 根因之一）

B3 的 `effect()`（`unaided_colour_strong_unit_community.py:458`）在物体层标准差 sd=0 时返回 d=0、p=1，把「残差交换把 98.6–100% 接受行翻成供体色、无一例外」的最干净成功记成不过门。

修正规则（预注册，冻结后不改）：
- sd=0 且物体层均值 m>0：记 `degenerate=true`，自助区间退化为点（lo=hi=m），p=0.0，d 不定义（None）。**过门判据 = lo>0**。
- sd=0 且 m≤0：记 `degenerate=true`，p=1.0，d=None，不过门。
- sd>0：与 B3 完全相同（d=m/sd ≥ 0.20、物体整群自助 95% 下界 > 0、BH 5%）。
- 主检验 T-S / T-SM、供体正对照 res@B39 / res@B34、单层剖面与 wide 家族的过门判定全部改用此护栏；匹配组减除（T-SM）与头检验（T-H2'）同理。
- 所有 conclusion 表项带 `degenerate` 字段；退化过门的表项在判决表里单独标注。

### 1.2 头检验双侧 + 期望符号（修正 B3 缺陷之二）

机制假设（Phase 3768 §6.3）：前 8 头向 B34 G⁺ 写入颜色方向，置零后本色对 rival 的间隔**下降**（ΔM<0）。B3 方案把 T-H2 写成单侧 d≥+0.20，与数据强负向相反。

修正规则：
- **T-H2'（双侧）**：ΔM 变化（置零 − 匹配集合平均）满足 d ≤ −0.20 且自助 95% **上界** < 0（间隔显著下降，期望方向），BH 5% 后拒绝 → 头写入者成立。
- 若方向相反（d ≥ +0.20 且下界 > 0）：记「反向显著」，不计入写入者，在结论表单独披露。
- T-H4（色到色胜出改变率比匹配高 ≥10 个百分点且下界 > 0）保持为支持项，不变。
- 期望符号在方案与本节写明（R-MET-49 第二款）。

### 1.3 自检必须含退化用例（R-MET-49 第三款）

`selftest` 新增四个 planted 用例：
1. 全 1 向量（所有物体层效应恒正）→ `degenerate=true`、lo=hi=m>0、过门；
2. 全 0 向量 → degenerate=true、p=1、不过门；
3. 全 −1 向量送入 T-H2' 判据 → 过（间隔显著下降）；
4. 全 +1 向量送入 T-H2' 判据 → 反向显著、不过 T-H2'。
另保留 B3 全部既有自检（臂结构、提名、判读表、植入单层效应）。

### 1.4 候选规则 R-MET-49（本轮落地）

判据须在退化输入（零方差、全 0、全 1）上有定义；单侧检验必须在方案里按机制假设写明期望符号；自检必须含退化用例与方向用例。

## 2 材料（全新，与 B3 不重叠）

| 层位 | 行数 | 物体数 | 来源 | 说明 |
|---|---|---|---|---|
| old | 390 | 195 | 归档 `run-a14e8pwn`（逐位复用） | 技术锚：基线与归档逐值相等；供体均值与 B2 归档逐值相等 |
| newobj | 356 | 178 | 图集 `real_object_color_atlas_v1/questions.jsonl` 原样行 | 全新物体：名词未在 OLD/IC/NM 三族 335 个名词中出现过 |
| newphrase | 350 | 175 | 两个全新对话模板（见 §2.1），CPU token 化 | 全新物体（与 newobj 名词不相交）+ 全新问法 |

### 2.1 名词选择规则（确定性，冻结于本轮，只依赖参照不依赖模型输出）

候选资格（全部满足）：① 名词不在 fixed 195 ∪ identity_controls ∪ name_memory 的 335 个名词中；② 图集恰好两框架且两框架 `expected` 一致；③ `expected` 属于 11 基本色；④ 两行 input_ids 均 ≤64。
排序：`sha8(METHOD + '|order|' + noun)` 升序。
选样：newobj 先选，逐色配额 ≤25，直到 178 个；newphrase 从剩余名词按同规则选 175 个。两集合不相交（代码断言）。
参照色分布（选样结果，冻结）：newobj {black 25, green 25, brown 25, white 25, red 25, gray 25, blue 12, yellow 13, orange 3}；newphrase {white 25, black 25, red 25, brown 25, green 25, gray 14, blue 19, orange 7, yellow 7, pink 3}。候选池共 1010 个名词。无 purple 候选（图集中 purple 参照名词均已被用或不过资格门），purple 只能作为接受行色类出现在分析里，供体类平均将自然缺失 purple 列（ok 掩码按 ≥3 题过滤，与 B3 机制相同）。

### 2.2 新问法模板（逐字冻结，chat 包装与归档 name_memory 完全同构）

- frame 0：`You are helping with a children's picture book. Think of an ordinary {noun}. What color is it typically in everyday life? Reply with only one lowercase English basic color word.`
- frame 1：`Write one short encyclopedia line: in common experience, a typical {noun} is usually what color? Answer using exactly one lowercase English basic color word.`
- 包装：`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
- 已验证：同一 tokenizer 对归档 name_memory prompt 重编码与其 input_ids 逐位相等；两模板宽度 40–49 token。
- `expected` 取该名词图集两框架一致的参照色（照片频率参照 argmax；与 newobj 同源）。`expected` 只用于物体对半分层（典型色分层稳定哈希），不参与供体分类（供体类平均按运行内基线胜出色归类，与 B3 相同）。

### 2.3 开封状态披露

全部新名词的无档案基线答案存在于图集 3193 归档（与 B3 的 NEWOBJ 来源状态相同）：这些名词此前被问过、答案已归档，但**未参与** B 步单元提名、未参与 B2/B3 供体构造与任何判决，也不在 B3 确认轮的 1096 行内。本轮它们首次进入干预与分析。这不是盲测材料；结论限定为 E2 复现级。

## 3 干预臂、终点、阈值（与 B3 完全一致，不变）

- 531 臂：sw1 单层单元交换（B32–B37 × {gp,g5} × own/rival/third × 两折 × 三层位；B34 另有 6 匹配组与常开集）、swP 持续交换（B34→B39，复现对照）、full 整向量单层、res 残差类平均交换（B34/B39 输入）、head 前 8 头置零 + 3 匹配集合 + 4 单头、pc-e 末位线性注入、sham ×4。
- 终点：首 token 归十一色词表；D₁ = [rival 供体→rival 色] − [third 供体→rival 色]；物体整群自助 2000 次；阈值 d≥0.20、BH 5%、sham KL≤0.02、闭合门 ≤5%、pc-e ≥90%。
- 单元组、匹配组、常开集沿用 B 步归档提名；OLD 供体沿用 B2 归档并要求运行内重算逐值相等。
- 分块：OLD 12 行/包（归档布局），新材料 30 行/包。

## 4 判决表（冻结）

1. 技术门任一不过 → `TECH-FAIL（技术门）`。
2. pc-e 不过 → `TECH-FAIL（正对照·终点）`。
3. res@B39 在 OLD 过不了修正判据（含退化护栏）→ `TECH-FAIL（正对照·供体）`；新层位 res@B39 不过门则该层位系数读数不进判决（标不可解释）。
4. 主检验 6/6 过 T-S'∧T-SM' 且三层位可解释 → `SINGLE-LAYER-CONFIRMED`；OLD 两项过而新层位有不过/不可解释 → `SINGLE-LAYER-PARTIAL`；OLD 有不过 → `SINGLE-LAYER-NULL`（持续臂 OLD 过 T-S' 记 `MULTI-LAYER-ONLY`，否则 `NOT-REPLICATED`）。
5. 头检验 ≥1/3 过 T-H2' → `HEAD-WRITER`；0/3 过且功效达标 → `NO-HEAD-WRITER`（对齐能量前 8 头集合置零写入排除集）；功效不达标 → `POWER-INSUFFICIENT`。
- 总判决 = 第 4 行 + 第 5 行。判决后不调阈值。
- 本轮任何层位的过门若依赖退化护栏，在结论里逐项标注（B3 的教训：不允许隐式通过）。

## 5 规模与功效

- 行数 1096（390+356+350）、58 包、531 臂；预计 GPU ≈ 2800 s（B3 实测 2763.9 s，同形），< 3 小时，按 AGENTS.md 第 13 条可直接运行。
- 功效（d=0.20，物体层）：old 195 → 0.875；newobj 178 → 0.845；newphrase 175 → 0.840。三层位全部 ≥0.8（B3 的 NEWOBJ 0.74 短板由 178 全新物体补齐）。
- 预算上限 CAP=7200 s 墙钟。

## 6 边界与适用范围

- 单模型单快照（Qwen3-14B bf16）、单机单卡；只干预答前位置；类平均供体；首 token 归十一色词表。
- 过门只说明「B34 层 G⁺/G⁵ 激活系数携色且被下游读取」在全新名词与新问法上复现（E2 复现级、材料独立）；E3 需跨模型迁移（GLM4-9B，后续轮）。
- 退化过门（若有）的强度弱于有方差的过门：残差类供体的退化成功只说明方向性翻转，不给出效应量。
- 排练（SMOKE 6 包）输出只用于技术门与时长推算；B3 排练曾据其修订数值噪声门（0.01→0.02），本轮沿用 0.02，不再改门。

## 7 判决后的动作（预注册分叉）

- `CONFIRMED` 系：进入 C 步（靶 = 前 8 头的上游：谁给 (29,14) 等头提供按物体索引的颜色）；同时启动 GLM4-9B 移植轮方案。
- `PARTIAL` 系：以 OLD 为准进 C，新层位供体与泛化另查。
- `NULL / NOT-REPLICATED`：单层系数子路线写入排除集，禁同子空间再开。
- 无论判决如何：R-MET-49 记入规则账本；B3 与 B4 的量具教训合并复盘。
