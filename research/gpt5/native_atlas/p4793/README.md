# P4793 · GLM B36 动作与具体用途

[实验报告](../../../../tests/gpt5/result/p4793/README.md) · [行为图](../../../../tests/gpt5/result/p4793/results.png) · [输入](../../../../tests/gpt5/result/p4793/panel.json) · [冻结组](../../../../tests/gpt5/result/p4793/test.json)

### 查询一条证据

按 [自然生成](natural.csv) 的 seq 连接 [原生乘积](nodes.csv)、[逐题分支](responses.csv)、[分差详例](examples.csv)。层、位置、单元、生成步均从 0 起。A 为首动作词之前，D 为自然回答中第一个预定细节词之前。观察是原始 SiLU 后门控、Up 和乘积。群干预是 B36 输出端撤除 Down 列写入，全词表重算到自然句界。

- 144 与 145 两条指针式电流表。A 组 9720、950、1838 等，D 组 529、5595、11583 等。撤 D 后两种表达都在 current 前插入 the。撤 A 未改变这两句。供体功率表和计时器均未恢复精确原句。仅确证本组对词竞争的影响，未确证单个成员和独立知识定位。
- 212 量杯撤 D 后由 measure liquids 改为 measure the volume of liquids。量壶和量杯原本都生成 liquids，量壶可恢复，计时器失败。61 里程表单撤未翻转，仅联合改变限定词。270 牛排刀细节退到更宽泛的 meat。
- [动作与细节群交集](pairs.csv) · [名单、局部读出和活跃对照](units.csv) · [细节相似性](geometry.csv)。A_at_D 表动作候选群并集在细节位置的自然乘积。read 是基于发现集输出行的局部投影，不能代替后续真实计算。
- [四格](four.csv) · [分组分母](counts.csv) · [回填](rescue.csv) · [变化原句](contrasts.csv) · [事后逐条审阅](review.csv)。Dflip 仅比较历史相同的细节步，整句变化保留历史已变的情况。same 是同动作同细节类独立供体，other 是同动作异细节类，wrong 是反向使用另一位置名单，control 是活跃对照。primary 为 123 个新整名的主比较。单撤细节与联合输出在主比较完全一致，跨问法互斥换值未证实。
