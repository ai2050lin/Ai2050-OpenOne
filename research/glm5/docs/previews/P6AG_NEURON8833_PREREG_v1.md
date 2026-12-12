# P6AG_NEURON8833_PREREG_v1（Phase 3945）

日期：2026-12-11 05:22 ｜ 模型：GLM4-9B ｜ 材料：p6x.true_material（TRUE_L1 A/B 双词表）+ p6k STD prompts（跨任务自然句）
脚本：tests/gpt5/p6ag_neuron8833.py ｜ 结果：tests/gpt5/result/p6ag_neuron8833/
预留：phase_allocations.jsonl pid 44772 @ 2026-12-11 05:19:16（3944 已被并行会话预留：审计补记）

## 背景（P6af 3941 未决问题）

L4 公共模巨模（有效秩 1.0）载体=跨材料单神经元 **#8833**（top1 能量 96.8%，A/B 词表同一；top-16 重叠 15/16）。恢复子网 KO→巨模坍缩至 0.128/0.125（随机≥0.999）。遗留：①触发条件（存在性 vs 内容性 vs 常开）；②单点因果（能量集中是否=因果集中）；③单点 KO 是否伤类几何（P6af 判读「单点≠类几何单点承载」待验证）；④充分性（注入能否再造巨模）。

#8833 索引从 P6af report.json 的 energy_share top_idx 读出并断言（不硬编码）。

## 预注册设计与判决门（跑前固定）

### V1 激活谱 / 触发条件
三细胞 HH 捕获（span 位置 #8833 激活，per-row）：
- FULL：TRUE_L1 prompts（fewshot 场）
- ISO：孤立词（无场）
- XTask：p6k STD 64 条（跨任务自然句，含 fewshot 前缀）
统计：中位、IQR、>0 行比例、FULL/ISO 中位比。
门：FULL/ISO ≥10 且 XTask 同量级 → `FIELD-GENERAL`（有场即触发，跨任务）；FULL/ISO ≥10 且 XTask 低一个量级 → `FIELD-TASK-SPECIFIC`；FULL≈ISO 且高 → `ALWAYS-ON`；FULL≈ISO 且低 → `INERT-HERE`。

### V2 单点 KO 必要性（ISO0 巨模，P6af 协议）
臂：KO #8833 单点；KO top2-6 单点（能量梯度 5 臂）；随机单神经元 ×20。
指标：MD norm ratio / dir_cos / cm。
门：ratio(#8833)<0.5 且 top2-6 坍缩比随能量排名单调 → `NECESSARY-GRADIENT`；ratio<0.5 但梯度不单调 → `NECESSARY-NONGRADIENT`；ratio>0.8 → `NOT-NECESSARY`（能量≠因果）；其他 → `PARTIAL`。

### V3 单点 KO 类几何保持（FULL 材料 MD 场）
KO #8833 vs 随机单点 ×10（同预算）：类 eta²（16 类 l1）与分层二折 NC 解码 acc。
门：|Δeta²|<0.05 且 |Δacc|<0.05 → `GEOMETRY-SPARED`；否则 `GEOMETRY-DEPENDENT`。
（对照必须为随机单点而非不 KO——排除捕获噪声。）

### V4 注入充分性（ISO 前向，自写单点注入）
把 #8833 的 HH 值置为 FULL 场其 per-row 均值（site 校准：标量直接取经验均值），其余不变；对照注入随机单点（同幅度）。
门：注入后 ISO MD 在巨模方向 m 的投影 ≥ NAT(ISO) 投影 + 0.3·‖m‖ 且随机单点对照 < 一半 → `SUFFICIENT-CANDIDATE`；否则 `NOT-SUFFICIENT`（巨模需多点协同）。

## 预期与替代解释
预期 V1=FIELD-GENERAL（P6y/P6ac「有场即压」）、V2=NECESSARY-GRADIENT、V3=GEOMETRY-SPARED、V4=NOT-SUFFICIENT（若单点即足，类几何残差解释需重写）。替代解释：#8833 若为「上下文在场指示器」而非内容载体，V3 必然 SPARED 且 V4 可能 SUFFICIENT（再造的是巨模方向而非内容）——两判决须组合解读。

冻结：freeze1 后仅修崩溃类 bug，改动重走四段。

### v2 修订注记（smoke 后，2026-12-11 05:24，实现稳健性修正——门实质不变）
- smoke 结果：V2=NECESSARY-GRADIENT（ko8833 ratio=0.237 dcos=0.983；top2-6 单点 KO 0.93-1.00 全无效应——能量第 2-6 名合计≈3% 能量对应近零因果；随机单点全 1.0）。V3 eta2 增量 d_eta=0.000（类几何不动），acc=nan 为 smoke 材料每类 1 行退化（空折）。
- 修正：①V1 门补「高/低」判据（预注册原有）：#8833 HH 均值在全体神经元分位 ≥0.95 记高，否则低——分位用本捕获 hh_mean 计算；②V3 折空/类<2 行时 acc=nan 且判决仅用 eta²（main 下断言每类≥2）；③V4 注入尺度失控（val 为 FULL 巨值→输出爆炸、投影失解释）→ 改尺度扫描 α∈{0.01,0.1,1.0}，判决=存在 α 使投影增益≥0.3‖m‖ 且 MD 范数比≤10 且随机对照增益<一半；④proj 增益基线=ISO nat。
