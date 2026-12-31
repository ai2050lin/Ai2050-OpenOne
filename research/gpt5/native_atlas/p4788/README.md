# P4788 · 内容词决策与知识层级

[完整实验、计算与限制](../../../../tests/gpt5/result/p4788/README.md) · [主问题的对照图](../../../../tests/gpt5/result/p4788/windows.png) · [原始轨迹](../../../../tests/gpt5/result/p4788/case_results.jsonl) · [前轮](../p4787/README.md)

每个模型各自从倒数第四块选颜色、类别、用途各 64 个原生单元。全部零基，位置按有效前缀计，生成步 0 预测第一词元，1 在第一词元出现后预测第二词元。按属性、模型、物名和 row 关联。可从 tokens 表的 step、case 回查同一版 trace.npz 的 index 与 keep。功能表给出冻结标签分差变化，真实首选及完整句另读。不要以标签分差代替全词表竞争。共同单元是两次选群的交集，跨模型没有编号对应关系。

| 模型、受测块 | 名单和跨句干关系 | 原生激活 | 逐词记录 | 首次分歧 | 功能 | 交集补充验证 |
|---|---|---|---|---|---|---|
| Qwen3-14B B36 | [群与来源](qwen.json) | [分支](qwen_units.csv) | [决策](qwen_tokens.csv) | [时点](qwen_timing.csv) | [按值](qwen_function.json) · [按物体](qwen_function.csv) | [13 臂](qwen_replay.csv) |
| GLM-4-9B B36 | [群与来源](glm.json) | [分支](glm_units.csv) | [决策](glm_tokens.csv) | [时点](glm_timing.csv) | [按值](glm_function.json) · [按物体](glm_function.csv) | [13 臂](glm_replay.csv) |
| Llama-3.1-8B B28 | [群与来源](llama.json) | [分支](llama_units.csv) | [决策](llama_tokens.csv) | [时点](llama_timing.csv) | [按值](llama_function.json) · [按物体](llama_function.csv) | [13 臂](llama_replay.csv) |

### 哪些边有因果证据

- Qwen 第 273 行 table，type 表达。B36 两个类别名单交集为 5923、10117、269、12871、11094、4732、5019、4878、7061、1751、2898、5991、1873。整群撤除可使完整续写从家具切换到数据结构，拆分补测中单撤交集也能改下一词，余下 51 个、最大写入者 5019 和配平对照不能。交集只在一条输入上改首选，另三种表达未复现。保留为局部词义竞争候选。
- GLM 第 152 行 dandelion。B36 交集为 6493、1925、13179、1522、8263、2932、3664、1324、13440。两种原表达下单撤交集导致 flower 变 plant，回填 poppy 消除此变化。整群等幅也可使 type 表达变宽，另外两个前缀未干预已答 plant。保留为具体程度候选。
- Llama B28 交集为 4306、13921、9388、8111、7913、4859、2545、12489、6786、3799。存在词片、修饰语和词义混淆。第 251 行 lorry 整群撤除后首词 vehicle 换 truck，完整句仍可接受。保留响应记录。
- 浅中层同值相似性只属于观察证据。所有交集均为事后拆分，固定 of 只测一个生成步。九组均未取得相对等幅对照的确认性换值证据。主名、上下位、同义、第二词义和属性事实需分别标注。
