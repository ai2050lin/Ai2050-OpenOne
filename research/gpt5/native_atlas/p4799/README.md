# P4799 · GLM 的 B36 支持作用与上游物名内容

[实验与完整例子](../../../../tests/gpt5/result/p4799/README.md) · [救援图](../../../../tests/gpt5/result/p4799/route.png) · [快照及协议哈希](../../../../tests/gpt5/result/p4799/final.json) · [上轮](../p4798/README.md)

编号从 0 起。所有干预在回答第一词片前的最后一个提示位置。后续自由生成。以下数字取不同部位工作色不同的新问法，63 个实体共 126 条，匹配供体时限 120 条。工作色来自人工面板，允许品种和地域例外。

|原生对象|实测证据|不能推出的结论|
|---|---|---|
|B36 MLP 9884|单撤损伤 9 条，其中 8 条与撤群损伤重合。撤 16 单元后只补此单元救 10/11。该题上的乘积、Gate、Up 可回查。|不能指定颜色。补错部位的 9884 也救 9/11，另伤 3 条。|
|B36 MLP 13001、对照 1799|按 9884 的 Down 写入范数，在撤群上分别补入，救 6、1 条。13001 反向救 0 条。|等幅度不保证同功能。控制仅限这两个方向。|
|B38 冻结组|单撤损伤 0，和 B36 同撤后损伤从 11 变 6。|存在非加性，未证实自主补偿。|
|B26/H6 及 B27–35 各一头|十头换异色 V 损伤 17，单换 H6 损伤 12，保留 H6 换其余九头损伤 8。复原 B36 全群救 0/17。|复原失败排除简单单中介解释。H6 并非唯一通路，身份特异性未过门。|

### 读表方式

- [纠错后实际增量](adjust.csv) · [等量结果](adjust_effects.csv)。follow 中 keepCtrl 仅配平终值，已废弃。采用 adjust 中 plus0 至 plus15，对原活跃值增加已配平的写入。1799 为 plus0，最高的 139 救 7 又伤 5。

- [配对与供体](pairs.csv) 的 case 是受体，seq 是自然题索引。ss、sd、ds、dd 两字母依次表部位与颜色，s 同、d 异。供体须异家族、同模板。空值为未测。配平项 matched 限 ss 与 sd 的总长和物名片数。原始语句见 [面板](../../../../tests/gpt5/result/p4799/panel.json)。
- [分群与逐单元因果](neurons.csv) 中 shared 为旧库均值平方所占能量，hue、slot 为控制另外两因素后的增量解释份额，不必加和为一。先选颜色，再选部位，再选共有，最后为余组。Gate、Up、Z 列为受体改变前后的平均绝对变化。[头候选](heads.csv) 的 proxy 为直接投影方差，不代表实际传递占比。
- [完整生成](responses.csv) · [主分组](effects.csv) · [路径救援](chain.csv) · [配对对照](contrasts.csv)。lost 按完整单色答错，strictLost 另要求简单色词，textChange 包含格式。saved 在相应基线受损时回正，newLoss 为其余题中新损伤。effects 默认以 off 为基线，不能把每个 saved 都当作补回实验。dm 以原答首片对全词表最强对手的分差变化计。只对 primary 的 ss 对 sd 设检验门。
- [事后单元与逐头完整生成](follow.csv) · [事后汇总](follow_effects.csv) · [损伤例](exceptions.csv) · [两轮回放](recheck.csv) · [同目标色对照](specificity.csv)。keep0 为只留 9884，restoreWrong0 为错部位群去掉 9884。only26、same26 是只换 H6 的异色或同色 V，skip26 为换九头。keepSD、fixSD 为十头换异色后补原 9884、原全群。hit 列对两种供体一律判 sdColor。不同受体会复用供体，分母不能当独立物种数。
- [首轮原始轨迹](../../../../tests/gpt5/result/p4799/route/trace.npz) 和 [补测轨迹](../../../../tests/gpt5/result/p4799/follow/trace.npz) 以各自 idx 索引。nodes36、nodes38 的第二轴依次是 SiLU 后 Gate、Up、原乘积、实际乘积、对照原值与实际值。heads26 至 heads35 为首头物名质量、原写入范数、首头改变量、次头改变量。索引顺序见 [冻结名单](../../../../tests/gpt5/result/p4799/test.json)。
