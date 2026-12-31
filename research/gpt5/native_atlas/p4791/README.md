# GLM-4-9B-Chat-HF · B36 / 1925

[研究记录](../../../../tests/gpt5/result/p4791/README.md) · [快照与来源](../../../../tests/gpt5/result/p4791/verified.json) · [上轮九单元](../p4790/README.md)。0 起，首个生成决策与生成内容前的决策分开。命名为「花卉名称相关门控，按语境调节花相关词片竞争」。限此快照与英文材料。

|关系|当前位置和证据|反例与边界|
|---|---|---|
|名称和问题 → Gate、Up|[452 道新题](native.csv)。Gate 跨属性区分类别。36 个花卉在类别问答 z 全正，问色时 18 个为负。|名称歧义和词根未消尽。bird of paradise 生成鸟义。|
|上游群 → 1925|[逐层名单](../../../../tests/gpt5/result/p4791/groups.json) · [逐问投影](upstream.csv)。B29–35 每层 2G、2U、4C。G 为 Gate 投影组差，U 为花卉内 Up 协方差贡献占比，C 为活跃对照。两个类别问法 G 组均以 B29/13434 直接贡献最大。联合撤除对 z 的作用均超过配平组。|单元投影是直接连接分账，因果限固定群。单独恢复 1925 只还原 1/21 条上游改变的完整短答。|
|1925 → 具体词元|[静态列](static.csv) · [±2 定幅](pulse.csv) · [主测逐题](vocab.csv)。每个问法跨新名字取平均，正向首位为「花」98707。载入 CSV 时保留前导空格，残缺字节以 token ID 为准。|flower 对 plant 的符号同向 449/452，但单撤改变真实首选仅 3/452。|
|回答中的内容位置|[同位两次补测](content.csv) · [完整句](../../../../tests/gpt5/result/p4791/content/cases.csv) · [上游](../../../../tests/gpt5/result/p4791/bridge/cases.csv)。item 1 的第 21 位，撤九后仅恢复 1925 可使 plant 恢复为 flowering plant。|同词 14 条只有 1 条单撤翻转。上游撤除让同例变成 aster，单点救援失败。同位上游完整恢复 0/18。|

运行 ID 取各批 glm/done.json 的 SHA256，见主测及上游 check.json、补测 conclusion.json。逐题 item 与 [面板](../../../../tests/gpt5/result/p4791/panel.json) 的 row、form 区分题目与名字。保留局部因果功能，跨词形知识调用未证实。
