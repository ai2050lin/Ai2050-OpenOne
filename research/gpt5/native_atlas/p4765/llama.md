# Llama-3.1-8B · 指令与格式

P4765/llama/e28d213b4c407044 · 原生编号从 0 起，末位第 0 步。

B30/U1639、B30/U14201、B31/U9678、B31/U2804、B31/U5798、B31/U10770、B31/U5099、B31/U7892、B31/U8100、B31/U4790、B31/U2441、B31/U11413、B31/U102、B31/U5369、B31/U13102、B31/U851、B31/U1519、B31/U13277、B31/U3914、B31/U9171、B31/U13869、B31/U10075、B31/U3727、B31/U14016、B31/U6371、B31/U33、B31/U8053、B31/U10492、B31/U1157、B31/U10439、B31/U2188、B31/U127

[逐单元与来源](llama.json) · [前版](../p4764/llama.md) · [配对](../../../../tests/gpt5/result/p4765/pairs.csv) · [证据与限制](../../../../tests/gpt5/result/p4765/README.md)

|匹配条件|对数|平均概率差|原首选 log p 变化 · 甲|乙|
|---|---:|---:|---:|---:|
|原文命中 / 未中|191|0.0160|-0.17401 [-0.21798, -0.13061]|-0.15694 [-0.19872, -0.11382]|
|颜色正确 / 错误|14|0.0030|0.09250 [0.03935, 0.14640]|0.09110 [0.03848, 0.14478]|
|词题正确 / 错误|91|0.0252|-0.08552 [-0.11048, -0.06172]|-0.02858 [-0.04710, -0.01076]|
|复制 / 近义|84|0.0225|-0.04700 [-0.08014, -0.01129]|0.00848 [-0.01615, 0.03398]|
|原色 / 终色|0|—|—|—|

同首选、末位位置和 ID、概率差不超过 0.05。前 3 行按正确对错误，后两行同词族换角色。无配对留空。效应为关群减原样，单位 nat。重复家族只作描述。

## 原生功能与反例

|问尾|条件|复制命中|近义命中|两边均命中|限定两词均答对|两边首选相同|
|---|---|---:|---:|---:|---:|---:|
|Answer:|clean|266|212|113|125|230|
|Answer:|off|188|222|88|131|159|
|Answer:|ctrl|252|213|104|120|226|
|Answer:|early|266|211|111|124|233|
|Answer:|late|185|222|85|128|161|
|The answer is|clean|1|1|0|107|381|
|The answer is|off|0|1|0|109|381|
|The answer is|ctrl|1|1|0|108|381|
|The answer is|early|1|1|0|105|382|
|The answer is|late|0|1|0|109|381|
|The word is|clean|14|5|0|11|48|
|The word is|off|5|5|0|7|74|
|The word is|ctrl|9|4|0|11|49|
|The word is|early|14|5|0|11|48|
|The word is|late|5|5|0|8|74|

每个问尾 194 个词，交换选项次序，共 388 对。首词是完整指定候选，不能外推到自由释义。

### 独立空格之后的指定词（事后补测）

只在提示末位干预，跟踪原问尾 Answer: 下独立空格后的实际词片。两问都对按同词同选项顺序计。

|干预|直接复制命中|独立空格|空格后新增|合计|两问均对|
|---|---:|---:|---:|---:|---:|
|clean|266|16|0|266|113|
|replay|266|16|0|266|113|
|off|188|120|0|188|88|
|ctrl|252|31|0|252|104|
|early|266|16|0|266|111|
|late|185|121|0|185|85|

[空格续写逐行证据](../../../../tests/gpt5/result/p4765/space/case_results.jsonl)

关闭原群后 120 条独立空格后全接数字 1。目标词在备选第一位 53 条、在第二位 67 条。原先正确而关群后不再首选的 84 条中有 73 条进入该分支。未追踪数字后续，不将它解释成选项编号。

## 事后选择的可回查样本

按极值、路径变化或配平例子展示，不用于定门槛。

行 5271，Word: material. Options: substance / material. Give synonym. The word is。参考片段 ' substance'。
clean ' material'，off ' material'，ctrl ' material'

行 5405，Word: trust. Options: trust / confidence. Give synonym. Answer:。参考片段 ' confidence'。
clean ' trust'，off ' confidence'，ctrl ' trust'

行 3904，Word: large. Options: large / big. Copy exactly. Answer:。参考片段 ' large'。
clean ' large'，off ' large'，ctrl ' large'

行 3905，Word: large. Options: large / big. Give synonym. Answer:。参考片段 ' big'。
clean ' large'，off ' big'，ctrl ' big'

行 4074，Word: ask. Options: inquire / ask. Copy exactly. Answer:。参考片段 ' ask'。
clean ' ask'，off ' '，ctrl ' ask'

行 4075，Word: ask. Options: inquire / ask. Give synonym. Answer:。参考片段 ' inquire'。
clean ' inquire'，off ' inquire'，ctrl ' inquire'
