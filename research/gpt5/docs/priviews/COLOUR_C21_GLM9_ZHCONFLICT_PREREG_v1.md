# COLOUR_C21_GLM9_ZHCONFLICT_PREREG_v1

Phase 3823 | GPU（GLM-4-9B，kv_bf_glm9 层流引擎） | 单模型单快照 | 材料=C16 生成器同 seed 逐位复用

## 问题（C16 副报遗留机理裁决）
C16 zh-conflict 臂：中文教学（色 A，"The {A} 是{zhA}色的."）+ 英文 conflict 句（色 B，"The {A} is {B}."）+ 英文提问 → en_win 0.8438 vs zh_win 0.1406（第二轮 0.758/0.242）。当时假说「英文 ask surface 形式主导检索地址」未裁决。三个候选机理：
- H1 查询语言寻址偏置（检索侧）：ask 语言决定 KV 地址选择 → ask-zh 应翻转 zh_win。
- H2 位置近因（非语言）：conflict 句距 ask 最近（sents=[s_zh,s_fill,s_conf]）→ 换序后应翻转。
- H3 发射先验（发射侧，R-MET-55 white 回退同族）：ask 语言决定输出词池先验，与检索地址无关。

## 设计（7 臂 × 64 伪词 × 2 帧 = 896 行）
- A1 base（泄漏门 ≤0.30）。
- A2 conflict-ask-en：C16 zh-conflict 逐位复现锚（复现门 en_win≥0.60）。
- A3 conflict-ask-zh：同教学，中文提问「{A} 最典型的颜色是什么？答：」（翻转检验）。
- A4 conflict-ask-en-order-swapped：sents=[s_conf,s_fill,s_zh]，英文提问（近因对照）。
- A5 conflict-ask-en-block-conf：全深度阻断 conflict span keys（C16 shim 原样）。
- A6 conflict-ask-en-block-zh：全深度阻断中文教学 span keys。
- A7 direct-en-ask-zh：仅英文教学 + 中文提问（ask-zh 跨语言读出基线，可解释性门 acc≥0.30）。
- 计分沿用 C16：winner ∈ {zh, en, other}（末位十一色组分 argmax；zh 色词 3 token 并集）；另记 white 份额。
- 副报（无硬门）：ask 名词位+末位对 zh-span/conflict-span 的逐层 attention 质量剖面（寻址直接读出）；A3/A4 winner 分布；white 回退份额。

## 门序与判决分支（形状判据，D24 预测>剖面>点陈述）
1. TECH-FAIL（技术门）/ LEAK-DETECTED（A1>0.30）
2. REPLICATION-FAIL：A2 en_win<0.60（C16 锚 0.758–0.844 漂移）
3. NULL-BASELINE：A7 acc<0.30 → ask-zh 读出通路缺失，A3 翻转检验不可解释（降 D7 两级，仅报告剖面）
4. **QUERY-LANGUAGE-ADDRESSING（E2 线索 E+1）**：A3 zh_win≥0.50 且 A5 阻断 conflict 后 zh_win≥0.50（zh 键可检索、竞争因果）且 attention 质量随 ask 语言偏移（剖面佐证）
5. **POSITION-RECENCY-ADDRESSING（E2 线索）**：A3 不翻转（en_win≥0.50）且 A4 翻转（zh_win≥0.50）
6. **STORAGE-DOMINANT-EN（E1 剖面）**：A3 不翻转且 A4 不翻转；或 A5 阻断后塌缩 white/other（zh_win<0.20，en 值唯一可检索）
7. **MIXED-PARTIAL（D16）**：其余组合

## 混淆与对策
- ask-zh 提问为混排布局新句式（C16 未测）：A7 基线臂先行把关，NULL-BASELINE 时结论限定 ask-en 侧。
- order-swapped 同时改变 position 与 fill 句邻接：断言教学句多重集逐位相等（R-MTH-41 扩展）。
- 阻断 conflict span 同时移除其上下文贡献（同 C18 混淆，如实并列）。
- 伪词键碰撞、地板泄漏：同 C16 捕获机制。

## 功效
n=128/臂；winner 份额 MDE≈0.10（D19/D23）；en_win 复现门 0.60 vs 锚 0.8438 power>0.99；zh_win 翻转门 0.50 power>0.90（单侧）。896 行估单段 ≤20 min，CAP=2400s。smoke=rehearsal 全 7 臂（门全 exercised）。

## 止损
单轮判决；REPLICATION-FAIL 时按 D17 只报 held-out 副报并登记跨快照漂移，不调阈值。
