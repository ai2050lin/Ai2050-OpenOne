# P4803 · GLM-4-9B-Chat-HF 跨表达原生单元与独立供体

[实验报告](../../../../tests/gpt5/result/p4803/README.md) · [问句及供体索引](../../../../tests/gpt5/result/p4803/test.json) · [逐题轨迹](../../../../tests/gpt5/result/p4803/case_results.jsonl) · [完整性清单](../../../../tests/gpt5/result/p4803/final.json)

全部层和索引从零起。答案生成前的最后一个有效位置。表内 V 是颜色协变候选组，与注意力的 Value 无关。I 为同类别同色内的稳定差异，F 为问法敏感性。三组均仅为发现定义。冻结后没有按干预效果重排。

| 图谱层次 | 入口与读法 |
|---|---|
| 原生群 | [members.csv](members.csv) 有 B36 三组各 32 个单元及 96 个配对参照。score 来自 P4802，自然波动最大的上下游投影来源列只作观察，未逐个阻断。 |
| 物体与表达 | [distances.csv](distances.csv) 按测试 case 和原始 seq 对回供体，量为发现集标准差标定的激活差 RMS。[relations.csv](relations.csv) 的 closer 为左供体较近数，delta 为右减左。 |
| 状态 | [stages.csv](stages.csv) 为整段词片均值和末位的全坐标欧氏距离，hs[j] 为进入块 j 之前。[crossed.csv](crossed.csv) 是事后同色、等长、同首片的成对物体跨表达余弦，cat=1 为同类，i/h 和 s/t 是两种表达，空白为零向量。[robust.csv](robust.csv) 的 drop 为 −1 用原值，0 为单位化，32 为剔除全板标准差最高的 32 维再单位化。otherAbs 为不共享物体的错配方向平均绝对余弦，未配平类别。 |
| 上游 | [sources.csv](sources.csv) 报 B35 注意力、MLP 和两支阻断后，逐题 B36 乘积变化三项的群内 L2 范数均值。各项不相加。B35 两支→B36 激活变化成立，B36 两群作为整答主要中介未通过。 |
| 生成 | [answers.csv](answers.csv) 逐题，idx 对应 trial 轨迹。首选词元分差对全词表最强其他词计算。[errors.csv](errors.csv) 复看严格未通过的颜色答句。alternative 只表示出现其他清单颜色且未出现目标词，retains 为只含目标色，mixed 多色，none 无清单颜色，limit 截断。 |
| 供体 | [panels.csv](panels.csv) 为分组汇总。saved 和 new 相对 ref，供体缺失不填零。natural 与 replay 仅校准，不算独立救援。[paired.csv](paired.csv) 只在两臂交集比较，plus/minus 为左/右独有整答通过数。样本包括主组 primary、发现域旧名 seen、其他旧名 held、新增 added。unseen 表示名称未用于本轮筛选，包含旧材料。 |

**保留反例。** 甜玉米 case 173 的 B36/13001 是 I 组成员。B35 同时阻断后只恢复 I 组可以答黄，独立同事实回填两组仍答绿。未做 13001 的单独干预。B36 联合消融造成的两次直接换色均没有合格同物异问，不能从同色物体的救回反推单一事实存储。
