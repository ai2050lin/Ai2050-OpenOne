# P4800 · GLM 物名内容、候选竞争与 9884 调用

[研究报告](../../../../tests/gpt5/result/p4800/README.md) · [图](../../../../tests/gpt5/result/p4800/competition.png) · [清单](../../../../tests/gpt5/result/p4800/final.json) · [P4799](../p4799/README.md)

原生编号从 0 开始，干预位置为第一生成步前的提示末片。主检无合格新家族。以下为工作色、非苹果非瓜类、皮肉异色、同长配平的 47 条受体，每条有两个异色供体。实验单位为重复问答，不能按 94 个独立对象解释。

| 节点或连接 | 当前证据 | 反例和边界 |
|---|---|---|
| B26/H6，B29/H22 物名 V → 首词片竞争 | 单换的供体对比分差分别 +0.310、+0.076。交叉分给两头的两个供体交换后，32/47 的分差变化偏向 H6 所接供体。 | 双头一起换，完整答色随两供体分别变换 0/47。等幅 H4/H21 同样产生方向偏移。 |
| 两头 → B36/9884 | 换源后 9884 乘积的 Up 分支平均绝对贡献 0.401，Gate 分支 0.135。原生加权投影和归一化可逐项核对。 | 路径受损 8 次，单补原 Up 救 1，单补 Gate 救 0。未验证专属内容。 |
| B34 MLP → B36/9884 | 事后按隔离的 34 条旧类别受体选取 16 个原生单元。复原后 9884 偏差略有缩小。 | 1 次救回伴 1 次新增错误。再次把 9884 钳回受损值后，94 条中无一改变正误。此边的行为中介未通过。 |

### 样本与逐题轨迹

- [受体与三源](receivers.csv) 的 seq、A、B、S 指向[面板](../../../../tests/gpt5/result/p4800/panel.json)。[主测生成](responses.csv) 中的 idx 对应[主测原生轨迹](../../../../tests/gpt5/result/p4800/route/trace.npz)，h26、h29 依次记录物名注意力总量、原写入范数、主头与对照头的改变量范数、物名项和改动的 Gate/Up 分子投影。unit 为 Gate 预激活、SiLU 后值、Up、原乘积、设定值、沿 Down 列的带符号写入变化、控制及目标写入幅度。
- [各臂](arms.csv) · [供体竞争](competition.csv) · [恢复与误伤](recovery.csv)。path 按 H6/H22 排序。0 原样，- 删除末位物名写入，R 以干净运行恢复原物名项，A/B 为不同第三色，S 为同色，a/b 为次头干预，c 为次头等幅撤量。raw 不配幅，fix、gate、up、group 分别恢复 9884 乘积、Gate、Up、B36 原群。AB 对 BA 的 L/R 代表 H6 所接来源。同路径操作重复不重复计证据。
- [分支](branches.csv) · [上游分子](projection.csv) · [逐题投影](trajectory.csv) · [事后候选](native34.csv) · [B34 补测](relay.csv) · [中介检验](mediation.csv)。relay 的 idx 对应[补测轨迹](../../../../tests/gpt5/result/p4800/relay/trace.npz)，source 的第二维是原值、操作后值、干净值，列序按[名单](../../../../tests/gpt5/result/p4800/relay/teams.json)。resetGate 与 resetUp 表示补回不同 B34 候选群，和直接改 B36 分支分开。
- [首词片原第二名](rivals.csv) · [完整答色损伤](rival_counts.csv) · [受体对照](per_case.csv) · [家族平权统计](family.csv)。后两类分析均为事后诊断。primary 行 n=0 的默认 p=1 是统计代码占位，未做推断。
