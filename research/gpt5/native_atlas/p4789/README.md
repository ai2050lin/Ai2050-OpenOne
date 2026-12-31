# P4789 · 固定类别群在不同词义和分类层级中的作用

[报告、例子与复算](../../../../tests/gpt5/result/p4789/README.md) · [新物体与多义词对照](../../../../tests/gpt5/result/p4789/overview.png) · [P4788 来源](../p4788/README.md)

固定位置为 type of 与 kind of 的 of，读出是此处的下一词及最多 18 步的完整续写。所有编号从 0 开始。前一版的类别名单交集和活跃对照原样使用，未在本轮择优。每个节点的 Gate 列指 SiLU 后输出。按模型、row 和 form 查实际输入，form 0 为 type，1 为 kind。逐单元写入范数不等于群合计范数。每个模型 JSON 保存原始运行摘要哈希和名单。主问对照为真实撤群及配平幅度，个别成员只有观察和直接投影。

| 模型与原生层 | 功能群与位置 | 跨词形和语境 | 竞争与完整句 |
|---|---|---|---|
| Qwen B36 · 13 | [索引](qwen.json) · [单元](qwen_units.csv) · [逐位置](qwen_cases.csv) | [同类](qwen_reuse.csv) · [逐词](qwen_pairs.csv) · [汇总](qwen_shift.csv) | [投影](qwen_readout.csv) · [两组指定词](qwen_targets.csv) · [多义](qwen_poly.csv) · [反例](qwen_contrast.csv) |
| GLM B36 · 9 | [索引](glm.json) · [单元](glm_units.csv) · [逐位置](glm_cases.csv) | [同类](glm_reuse.csv) · [逐词](glm_pairs.csv) · [汇总](glm_shift.csv) | [投影](glm_readout.csv) · [两组指定词](glm_targets.csv) · [多义](glm_poly.csv) · [反例](glm_contrast.csv) |
| Llama B28 · 10 | [索引](llama.json) · [单元](llama_units.csv) · [逐位置](llama_cases.csv) | [同类](llama_reuse.csv) · [逐词](llama_pairs.csv) · [汇总](llama_shift.csv) | [投影](llama_readout.csv) · [两组指定词](llama_targets.csv) · [多义](llama_poly.csv) · [反例](llama_contrast.csv) |

### 新增证据和停止条件

- Qwen B36。table 在无语境时撤群从家具义变数据义，等幅的另问与 couch 回填恢复，poppy 未恢复。加晚宴或计算机语境后，换入另一语境也没翻转首词。聚餐与计算机条件下 12871 的乘积分别约 +21.758 和 −.286。bass 的 11094、4878 也有明显分化。只有群撤除具有干预证据，不能据此给单元贴词义标签。
- GLM B36。dandelion 和 nasturtium 有花卉描述变宽的例子。可看[分组救援](glm_hierarchy.csv)和[逐句回填](../../../../tests/gpt5/result/p4789/hierarchy/glm/answers.csv)。同样自然回答 plant 的花卉也能救回 flower。局部干预支持竞争调节。三组固定供体的连续分差顺序不能直接推出赢家。
- Llama B28。coneflower 的首词从 flower 变 perennial，主句从花变多年生植物，delphinium 可以恢复，blackberry 不能。原领先 .01728，且物名含 flower，不外推独立语义。
- 三模型都可见名字和场景关系随层变化。跨上下文的类别向量仅用于观测。三组未通过新物体必要性主判据。旧例保留局部等级。先用独立供体和直接知识材料交叉类别与输出词，再决定是否有证据追上游。禁止从本轮激活强度排行推出必要性。
