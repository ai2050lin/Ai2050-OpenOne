# P4801 · GLM B36 候选颜色与原生单元群
[协议和实例](../../../../tests/gpt5/result/p4801/README.md) · [竞争矩阵图](../../../../tests/gpt5/result/p4801/competition.png) · [逐题索引](../../../../tests/gpt5/result/p4801/test.json) · [哈希](../../../../tests/gpt5/result/p4801/final.json)

固定 GLM-4-9B-Chat-HF、零基、首次预测前的提示末位。主描述 exact 指异色水果中三供体同位置、等长的 49 题，17 家族，严格新家族不足。全表 all 146 题。family 每家首题。相同物体、不同部位和重复供体不能按独立证据计。

- [原生成员](membership.csv) 列出固定色组并集 88 单元和共享候选 8 单元，正负指发现集平均激活沿 Down→词表颜色行的相对投影。例 B36/9562 在 49 题乘积均为正，同时入红绿白黑 P 与棕粉 I。37 个成员跨角色。投影选组会制造两侧重叠，不证明单元同时承担两项语义功能。
- [原生响应](units.csv) 对 146 题逐题列出 P、I、C 和三对照组，记录 SiLU 后 Gate、Up、乘积，单位为原始尺度。主试验按原答及原第二色选组，I 避开 P。结合 [回答](answers.csv) 的 idx 查 route/trace.npz 的 unit，维度依次为样本臂、Gate/Up/原乘积/实写乘积、组内位置。每组 8 位，顺序 P I C ctrlP ctrlI ctrlC。h26 和 h29 是物名注意力、写入范数、目标与对照增量范数、对 9884 两支的局部投影。不可直接解释为终点效应。
- [干预](arms.csv) 与 [相对配平对照](contrast.csv) 以原前两色对余九色计。rawY、rawK 是原第一和第二色分数变化，dY、dK 再扣余九色平均变化。held 按生成单色，sameTokens 按逐片，orig2 按全词表原第二词片。AB、BA 分别由 B26/H6、B29/H22 取相应供体。
- 事后 [固定 22 组效应矩阵](matrix.csv) 与 [逐题响应](fixed.csv) 用同一批题，I 不排除 P，列值是本色相对其余十色变化。固定臂 P0…P10、I0…I10 按红绿黄蓝白黑橙棕粉紫灰。fixed/trace.npz 中固定色臂每组重复三次索引，只读取首八位。 [排名分层](specific.csv) 中 rank=0 汇总、1/2 为原第一/第二、3 为第三及以后。effect 按假设取向，expected 为符号相符次数，strongest 指目标色绝对次序上在预测方向变动最大。目标上升不保证胜出。
- [分层追踪](formation.csv) · [拟合读数](predictions.csv)。lead 是 11 色赢家匹配数，末位直接投影与双位置预测分开。unfiltered 为事后全量非排除水果题，labelHit 对典型工作色，lead 对模型选色。原始位置和颜色读数可回查 base/trace.npz。
- **证据边界** 共享组去除破坏 17/49，单独补回共享组救 12 伤 2。瓜拉纳果皮换绿源和同色红源都答绿，不能据此标记身份移植。仅 P、I 等组操作有组级证据，9884 单列，其他成员尚无独立必要性证据。
