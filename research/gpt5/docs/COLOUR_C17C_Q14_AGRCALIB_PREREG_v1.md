# COLOUR_C17C_Q14_AGRCALIB_PREREG_v1

- 日期：2026-12-08 01:30（预注册先于 freeze）
- 性质：**校准终轮（baseline round）——不占 E 名额**（预注册声明）；G 通道校准预算 3 轮（C17/C17b/C17c，D12 族预算）本轮用尽，内置**止损条款**
- 模型快照：Qwen3-14B BF16（models/hf/Qwen3-14B，40 层 / hidden 5120 / GQA 40-8 / untied lm_head；与 C7 同快照同引擎族）
- 脚本：`tests/gpt5/unaided_colour_c17c_q14_agrcalib.py`（由 C17b 脚本派生）
- 引擎：`tests/glm5/kv_bf_qwen14.py`（W 线跨模型已验证；层流式 RESIDENT 默认 6 GiB，峰值实测 C7 ≈ 5.9 GiB ≪ 12 GiB 上限）

## 0. C17b 教训（输入，Phase 3812）

①四句式族全零吸引（1PP/2PP/3PP/关系从句 wrong_rate=0.000，argmax 与 margin 双口径 gap=0）；②keep_rate 复数臂系统性高于单数臂（方向与吸引预测相反）；③填充句"惰性"sham 不惰性（阻断前置填充句 keep 反升 0.32——KV 读取普遍性在语法域成立）；④基线 win=0.50–0.59：模型近半输出落在四动词池外，补全口径对 4B 区分度不足。

## 1. C17c 设计（一次实验拆两个混杂因子）

- **因子 1（规模）**：升 Qwen3-14B——4B 语法先验可能太封闭，吸引干扰需更强模型显现
- **因子 2（口径）**：双格式——`c`=补全式（C17b 原样 prompt，模型自由续写）vs `s`=槽位式（prompt 末尾追加字面 " ___"，模型在空位处产出动词；池外输出率应大幅下降）
- 臂：4 句式族（V1=1PP/V2=2PP/V3=3PP/V4=关系从句）× 2 格式 × sg/pl = **16 臂**；51 名词 × 4 帧（n=204/臂）= **3264 行**；BATCH=48（IO 主导，批量省层流读盘；C7 标定 2.04 s/row@B12 → 预计 ~25–35 min）
- 无阻断/sham 臂（纯基线校准；sham 惰性问题 C17b 已闭环登记）

## 2. 主判（预注册，判决后不调阈值）

- gap(v,f) = wrong_rate(pl) − wrong_rate(sg)（argmax 口径）；gaps_flip（同 tense 对 margin flip 口径）副报
- **存在性门**：∃(v,f)：gap ≥ 0.08 且 win(v,f,sg) ≥ 0.60 → **PHENOMENON-FOUND**（选中 (句式,格式) 冻结 C17d 因果轮预注册；校准轮不占 E 名额）
- 全部不达 → **NO-PHENOMENON + 止损条款生效**（E 负结果终局记账：4B/14B 双模型 × 补全/槽位双格式下主谓一致吸引错误均不存在，语法通道局部句法主导；G 通道校准预算 3 轮用尽，**通道挂起，不再第四轮同类设计烧 GPU**——除非出现改变判定依据的新证据或用户明确要求复开）
- **锚硬门**：max(win(V1c-sg), win(V1s-sg)) ≥ 0.60 否则 **NULL-BASELINE-ABSENT**（双格式基线都失败=测量口径仍不成立，禁解读 gap）
- 技术门败 → **TECH-FAIL**

## 3. 门与锚

- roundtrip 3264/3264；每臂首包 repeat 前向逐位相等；接线门（R-MTH-37/41）：8 个 (句式,格式) 对内 pl vs sg logits 最大差 >0（family#frame 内容键配对，禁索引直配）；布局同一性断言（同 variant×format×number 臂 input_ids 逐位同源）
- 复制锚（报告非门，D16）：V1c（补全式）臂对照 C17b 4B 归档（keep 0.50–0.59、gap=0.000）——预期 14B 补全式同样≈0；若 14B V1c gap 显著非零即与 4B 剖面分化，副报

## 4. 功效与预算

- gap 门 0.08、n=204/臂：MDE≈0.06（α=.05 双侧 power=.80，D19/D23）；经典效应量 0.2–0.4 下 power>0.99
- 预计单段 ~25–35 min（C7 标定外推，B48 折减）；CAP=6000s；smoke=rehearsal=全部 16 臂（门全 exercised）；launch 预计 <3h 无需授权

## 5. 副报

- 距离剖面：gap 随 PP 数/句式族/格式分布（2×4×2 全交叉）
- 双向 margin 轨迹（head 名词位/末位 × 40 层 × 4 动词方向投影，D25 全层打印）
- R-MTH-42：selftest 覆盖 PHENOMENON-FOUND / NO-PHENOMENON / NULL-BASELINE-ABSENT / TECH-FAIL 四档全过；launch 门键名（{V1..V4}{c,s}_numdiff）与 acquire 汇总键对照自查

## 6. 范围与 E 集声明

单模型（Qwen3-14B）单名词子域（规则复数）、of-PP 系句式族；不推广跨模型族（D10/D22）；校准轮无因果主张、不占 E 名额；NO-PHENOMENON 分支按止损条款升格为 E 负结果终局记账（预注册明示，非事后追加）。

## 7. 与收官矩阵的关系

本实验同时是「语法维度第三次补考」。无论结果如何理论都有净收益：FOUND → G 因果轮（E2）就绪；NULL → "参数硬齿轮 vs KV 软便签"分工假设获得 14B 侧行为级证据。
