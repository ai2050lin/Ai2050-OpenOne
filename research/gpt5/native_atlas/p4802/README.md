# P4802 · GLM 原生单元、颜色属性与名称事实
[测试记录](../../../../tests/gpt5/result/p4802/README.md) · [图](../../../../tests/gpt5/result/p4802/competition.png) · [材料与索引](../../../../tests/gpt5/result/p4802/test.json) · [清单](../../../../tests/gpt5/result/p4802/final.json)

## 使用方法

GLM-4-9B-Chat-HF，零基，提示末位、第一次预测之前。以 case 查 test.json 的 receivers，seq 连接原始输入、词片、跨度和 base 记录。trial 按 answers.csv 的 idx 查 trace.npz。所有单元均位于 B36 的 SiLU(Gate)×Up 后、Down 前。three/trio 指 9562、12412、1409，shared 指 9884、12282、1522、139、13440、10802、1543、12506，all 为二者并集。配平控制沿各自控制单元的 Down 方向单独计算，unit 记录该增量前的值，increment 为控制组另加的系数。

- [原生单元](activation.csv) · [候选色分数](effects.csv) · [同词元方向](sameToken.csv)。分数为消融引起的各色相对其余十色变化，五种词形平均。agree 是按 P4801 冻结方向与实测同号的题色格数，分母 11n。ctrlAgree 是把同一预测用于等幅控制干预。cosine 仅看十一色，有小幅向量不稳定风险。
- [逐层写入](sources.csv) · [累积投影](trajectory.csv) · [上游阻断](calls.csv)。所有写入使用最后实际 B36 归一化分母回算，非逐层提前预测。trajectory 的 stage 是已完成块数，36postAtt 在 B36 的注意力之后。signU 是前缀累积投影与终点 Up 同号比例。calls 的 dg、du、interaction 是乘积变化三项绝对值的样本均值，不是相加为一的归因份额。
- [逐题生成](answers.csv) · [各组损伤](panels.csv) · [配对原始值](pairRows.csv) · [配对检验](pairTests.csv)。primaryColor 和 primaryName 依次为 31 对完全相同首词元、长度差≤4、领先差≤1 的问答。newColor 是非选层的 147 条颜色条件。reuse 是 51 条旧物名新问式。dual 是同一对象的两种属性。saved 和 harm 以 base 栏标明的对应受损臂计算，只把实际恢复操作解读为救援。otherForm、same、cross、wrong 各臂材料不同，比较见 stats.json 中 donors 的交集。
- [反例](failures.csv) · [整答复核](review.csv)。lost 表示完整形式未通过，包含增词、结束变化和截断。contains 为未通过时仍含目标串的诊断；otherSingleColor 为原解析器可抽出单一其他颜色，不能推及实际物体的所有状态。
- [固定增量](signedEffects.csv) · [跨任务配对](signedPairs.csv)。事后独立运行 dose，使用相同输入与 P4801 确定的增量。每种颜色的变化取正负两次干预之差的一半，非对激活求导。flipZ、flipG、flipU 是自然条件符号是否相反；fixedCos 和 naturalCos 分别比较固定增量与自然消融的十一色变化向量。

## 证据等级

[激活异号与固定增量图](../../../../tests/gpt5/result/p4802/direction.png) · [按实际首词形复核](actualForm.csv)。用首词的空格、大小写对应的那一列代替五式均分，自然方向同向 13、13、16 对，固定增量仍各 31 对。

三单元有跨任务条件化读出，尚无选择性整答损伤。B34 MLP 和 B35 注意力的阻断能改变 B36 响应，补回十一单元无法覆盖上游损伤。蚱蜢与高尔夫果岭是同首词元异事实的例子，螳螂是救援失败例。不得将以上关系标成专属知识、唯一通路或已闭合的身份边。
