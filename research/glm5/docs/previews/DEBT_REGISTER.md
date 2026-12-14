# 研究债登记册（DEBT REGISTER，2026-12-14 建立）

> 工程债（LEDGER 死链 / MASTER_TABLE 位置 / 双标题 bug）已于 2026-12-14 清偿（见 §4）。
> 本册登记三项研究债的精确定义、现状与拟执行方案，供后续取 Phase 时引用。

## 1. P6p 反向（P6p vocab-reversal）
- **状态（2026-12-14 清偿，P4166）**：反向重测执行完毕，判决 **P6P_REVERSE_DILUTION_DOMINANT_NPreal_MTdil**。gap 阶梯（g_self A−B）：ISO0 +0.0417 → NP32 +0.0465（不缩小）→ ISO0-MT +0.0184（减半）→ NP32-MT +0.0004（归零）。3924「分词组合结构是词表效应的载体」叙述死亡，修正为 **span 长度稀释族伪象**（单 token 行为主 导，pos0 位置非唯一）；3950 审计 §4「叙述反向」结案。SELF-DRIVEN 主判决与 P6q 晚窗压制解除机制不受影响。详见 MEMO Phase 4166。

## 2. 复合律零命中（operator composite law zero-hit）
- **状态（2026-12-14 清偿）**：形式化草案落盘 `research/gpt5/docs/priviews/composite_law_formalization_v0.md`（零前向）。终局判决正式入册：**复合律=无代数结构**（无一阶同态/无干净高阶展开[三体冗余非成对可分解]/无系数矩阵表示），以**结构化覆盖算子**（覆盖支配偏序 ∨[B0≽𝔅、B4≽{B3,B5}] + 纠偏族[B1/B2 负份额族内冗余 0.525≪1.2] + 精确还原公理[P-EXACT 80/80]）替代。遗留：≽ 全组合 63 臂闭环验证（可选低成本）、δ_corr 剂量形式、跨任务泛化。

## 3. P3998 三问（E1 SAE 三问）
- **定义**：P3998 四线七步中的 E1=Gemma Scope SAE 接入，三问预注册：Q1 类几何特征族分离≥1.5×置换零分布；Q2 机制链 SAE 重述分支记录；Q3 两账第三度量比值≥2。P4002_E1A PREREG v1/v2 已建（docs/previews/），SAE 接入（独立 venv SAELens 6.x、gemma-3-4b L11-13、hook 双张量逐位等价门）从未执行——三问挂起。
- **现状**：协议就绪、执行未开始。BSF 预警已登记（SAE 单方向会压扁弯曲概念，OPEN5 补偿带若为弯曲流形则特征列表碎片化——E1 前置须记录此风险）。
- **拟执行**：venv 搭建（1 次会话）+ hook 等价门 + 三问 main（1-2 轮 GPU）。
- **优先级**：中（行业接入线唯一未动工项；需先确认 gemma 线是否重启）。

## 4. 工程债清偿记录（2026-12-14）
1. **双标题 bug**：`tools/memo_phase.py` cmd_append 修复——正文首行自带同号 Phase 标题时采用其标题且只生成一条（历史 4152-4163 均需手工清理，根因=工具总生成标题+正文又带标题）。
2. **LEDGER 死链**：MEMO 历史条目（28955/29035/29096）引用 `research/glm5/docs/CLAIM_LEDGER.md`，文件实际在 `previews/`——已建 stub 指回现役位置，单一维护点不变。
3. **MASTER_TABLE 位置**：确证唯一现役位置=`tests/gpt5/result/p3968_s6_theory_closure/MASTER_TABLE.md`（+ master_table.json）；THEORY_DECOMPOSITION_v3.md 两处引用已补全路径。
4. ~~Stage B B2 重算~~（当日已清）：B2 修正后 3/13（L31h10/L31h14/L26h19，others_max≤0.566 全部单族干净），report_stageB_full.json 已更新。
