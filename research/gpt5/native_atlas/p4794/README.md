# P4794 · GLM 量名生成与延后调用

[实测与边界](../../../../tests/gpt5/result/p4794/README.md) · [原始记录索引](../../../../tests/gpt5/result/p4794/final.json) · [跨阶段索引](../README.md)

只读 GLM-4-9B-Chat-HF 原生 MLP。这里的群名是发现材料的标签。整群因果作用不能分配到单个成员。层、单元、序列位置和生成步均从 0 计。

- [自然回答](natural.csv) 按 seq 连接 [首处干预](first_responses.csv) 的 id。负 at 表示未定位，含回答不完整或词元太晚。prompt 后的 answer 已含自然生成的前文。
- [单元与等幅对照](units.csv) 给出发现集上的激活差、输出投影、筛选分及 RMS。B36 的 384 个候选席位涉及 335 个不同单元，B38 涉及 326 个。B36/529 出现 9 次，B38/3718 出现 6 次。共享名单也可能来自相同首词偏好。
- [首次调用](first_nodes.csv) 与 [后续调用](late_nodes.csv) 记录 SiLU 后的 Gate、Up 及乘积。首处按 row 查对应接收者，后续按 row 对 [同历史配对](late_pairs.csv) 和 [续答](late_responses.csv)。free 是实际诱发，controlled 是自然模板添加 the，old 为 P4793 回看。旧例的 id 查 P4793。三者有重复，不能相加。
- [供体](donors.csv) 的 voltageAlias、formOnly、differentFact 分别表示电压异表达、归一化拼写相同但首片不同、同首片不同限定对象。用 [反例](contrasts.csv)、[改写逐条](grade.csv)、[分层计数](counts.csv)、[原句与量名救援](rescue.csv) 分开审查。other 是异量供体，wrong 是异量单元，equal 是等幅活跃对照。
- [忽略换行复核](extension.csv) 为事后分析，保留原始与延长后的回答。[两例再定位](revisit_responses.csv) 中第 569 行量名再延后一词，答案的水温细节没有恢复。第 393 行首次已有粘连的 distance。末段未完成、只有格式引导、题目回声均不能直接按物理事实判错。

**可追踪路径**　模拟电流表第 32 行，在位置 6 的 B36/B38 电流群撤除后先输出 the，位置 7 再读到 current。B36/529 与 B38/1099 只作可回查坐标。延后 30 行在完全相同的中间词下，第二次联合撤除的额外分差损失均值 0.00485，未检出量名的对象集合一致。保留后续再次读取的因果记录，暂不登记损伤触发的补偿边。
