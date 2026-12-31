# P4792 · 颜色与用途的内容词竞争

[本地报告与方法](../../../../tests/gpt5/result/p4792/README.md) · [行为对照](../../../../tests/gpt5/result/p4792/results.png) · [跨位置关系](../../../../tests/gpt5/result/p4792/relations.png) · [完整续写](../../../../tests/gpt5/result/p4792/case_results.jsonl)

### 从实测位置回到单元

|快照与块，编号从零起|8 色和 10 种用途的候选与活跃对照|自然 Gate、Up、乘积与读出投影|跨表达同值关系|
|---|---|---|---|
|GLM-4-9B-Chat-HF B36|[名单](glm_units.csv)|[逐题](glm_natural.csv)|[各位置](glm_relations.csv)|
|Qwen3-14B B36|[名单](qwen_units.csv)|[逐题](qwen_natural.csv)|[各位置](qwen_relations.csv)|
|Llama-3.1-8B B28|[名单](llama_units.csv)|[逐题](llama_natural.csv)|[各位置](llama_relations.csv)|

每个值 32 个候选和 32 个对照。task 或 attr 为 0 表颜色，2 表用途。form 为 0 表 A、1 表 B。seq 等于 2 × 行号 + form。role 中 units 为候选，ctrl 为对照。自然表是该行参考群的 32 项，gate 在 SiLU 后，read 是局部读出投影。群干预限定在预测首个新词元的位置，成员单独作用未测。

### 证据与反例

- GLM B36/7073、11834、3935 等照明群在手电筒 seq 280 被联合撤去，light 相对 illuminate 从 +.18162 变为 −.27630。等幅活跃对照保留 light，路灯回填恢复，校车回填不恢复。两种说法均正确，且路灯自身未过起始词门。只登记为群级表达竞争。跨属性名单交集 6 个，1654 在五种用途名单中重复出现，未单独确证其功能。
- [首选变化](changed.csv) · [分差和原文](examples.csv) · [同词不同细节](same_word.csv) · [逐问法](by_form.csv) · [合计](pooled.csv) · [关系表](relations.csv)。GLM 秒表和气压计共用 measure，两种具体知识均保留。颜色撤群与等幅对照改首选数相同。跨措辞知识必要性未过。
- [同物跨属性](../../../../tests/gpt5/result/p4792/glm/same_object.csv) · [同物跨表达](../../../../tests/gpt5/result/p4792/glm/same_fact.csv) · [供体资格](../../../../tests/gpt5/result/p4792/glm/cross.json) · [本地核验入口](../../../../tests/gpt5/p4792_manifest.py)。使用已封存分支和实际生成，不引入逻辑题。后续只在 GLM 验证具体内容位置。
