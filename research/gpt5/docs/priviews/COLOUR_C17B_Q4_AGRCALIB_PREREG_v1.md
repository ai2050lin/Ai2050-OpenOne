# COLOUR_C17B_Q4_AGRCALIB_PREREG_v1

- 日期：2026-12-07 22:55（预注册先于 freeze）
- 性质：**校准轮（baseline round）——不占 E 名额**（预注册声明，§7）；产出=选中句式+惰性 sham 状态，供 C17b 因果轮（C17c）冻结使用
- 模型快照：Qwen3-4B BF16（与 C7–C17 同源）
- 脚本：`tests/gpt5/unaided_colour_c17b_q4_agrcalib.py`（由 C17 脚本派生，派生器 `tests/glm5_temp/derive_c17b.py`）

## 0. C17 教训（输入）

C17（Phase 3809）TECH-FAIL 双根因：①of-PP 1PP 邻距模板基线零吸引（attr-pl wrong_rate=0.000——紧邻 head 的语境压制 attractor）；②sham 选在因果承重位（PP 虚词 span 阻断 keep_rate=0.000，对照无效）。

## 1. 设计

- 10 臂 × 51 名词 × 4 帧 = **2040 行**（frame0/2 现在时 is/are，frame1/3 过去时 was/were；n=204/臂）
- 句式族扫描（全部仅基线无阻断）：V1=1PP（C17 复制）/ V2=2PP / V3=3PP / V4=关系从句（the clerk checked）；*pl 臂全部 PP 名词复数、*sg 臂全单数
- 惰性 sham 探针：前置填充句 "The survey was completed in June."，V2pl-fill（无阻断对照）vs V2pl-fill-shamF（填充句 span 全深度阻断）

## 2. 主判（预注册，判决后不调阈值）

- gap_v = wrong_rate(V_pl) − wrong_rate(V_sg)（argmax 口径）；gaps_flip（同 tense 对 margin flip 口径）副报
- **存在性门**：∃V：gap_v ≥ 0.08 且 win(V_sg) ≥ 0.60 → **PHENOMENON-FOUND**（选中句式=全部达标者，取最大 gap 冻结因果轮）
- 全部不达 → **NO-PHENOMENON**（E 负结果记账：4B 语法通道局部句法为主，因果轮不开；升 14B 或换句式族再探）
- **惰性门**（报告非主判）：inert_gap=|win(shamF)−win(fill)| ≤ 0.05 → 填充句 sham 因果轮就绪；>0.05 → INERT-SHAM-FAIL
- 硬门：V1sg win ≥ 0.60 否则 NULL-BASELINE-ABSENT；技术门败 → TECH-FAIL

## 3. 门与锚

- roundtrip 2040/2040；repeat 逐位；V1pl/V2pl vs 各自 sg 臂 logits 差 >0；shamF vs V1pl 全深度投影差 >0（双位置取 max）；布局同一性断言
- 复制锚（报告非门）：V1 gap 对照 C17 归档 0.000（预期同样≈0）

## 4. 功效与预算

- gap 门 0.08 的 MDE≈0.07（α=.05 双侧 power=.80，D19/D23）；经典效应量 0.2–0.4 下 power>0.99
- 2040 行 ≈ 310s；CAP=1200s（投影门 <600s）；smoke=rehearsal=全部 10 臂

## 5. 副报

- 距离剖面：gap 随 PP 数/句式族分布；双向 margin 轨迹（head 名词位/末位逐层）
- R-MTH-42：selftest 覆盖 PHENOMENON-FOUND / NO-PHENOMENON / NULL-BASELINE-ABSENT / TECH-FAIL 四档全过；launch 门键名（V2pl-fill-shamF_off/_in、teach、teach2）与 acquire 汇总键对照自查通过

## 6. sham 设计依据

填充句与主句无句法/语义依存，且其阻断对照臂（V2pl-fill）与 V2pl 的差异（仅前置填充句）单独可测——三层隔离：①填充句本身惰性由 fill vs V2pl 对照检验；②阻断效应由 shamF vs fill 检验；③若①非零则填充句承重，INERT-SHAM-FAIL 如实登记。

## 7. 范围与 E 集声明

校准轮无因果主张、**不占 E 名额**。单模型单名词子域，不推广跨模型（D10/D22）。
