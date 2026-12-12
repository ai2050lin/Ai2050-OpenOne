# P6_BLINE_QWORD_KEYSIDE_PREREG_v1 (Phase 3904)

日期：2026-12-10 04:48 | 模型：GLM4-9B 本地快照 | 种子 39041
查重回执：MEMO（glm5）中 B 线仅有 3896 提案评估条目（未执行任何实验）；无同类已运行测试，本轮为 B 线首战。
材料偏差注记：3896 提案为 who/whether/how/what；HOW 方式答语无法构造单 token 封闭集（方式词多为多 token 且首字不互异），改用 WHERE（哪里）——四疑问词 {谁,什么,哪里,是否} 句法角色平行（主语问/宾语问/状语问/是非问），机制命题不变。

## 研究问题

疑问词条件化（同一事实因疑问词不同而答案类型不同）是否经**键侧词位表示**承载（P5ae 词类抑制图像的语法域迁移）：早块重置疑问词位为裸嵌入是否改变答案模式？注入**另一疑问词**的裸嵌入是否使答案**跟随注入的模式**？

## 材料（封闭集，单首 token 断言）

- 测试事实：主语 {爸爸,妈妈,哥哥,妹妹} × 动作 {打球,画画,唱歌,跑步} × 地点 {公园,学校,商店,医院} = 64 事实 × 4 模式 = **256 行**。
- 模式与答语（答语均为集合内单词，首 token 互异）：
  - WHO「{S}在{P}{A}。谁在{P}{A}？答：」→ 主语；WHAT「…{S}在{P}干什么？答：」→ 动作；WHERE「…{S}在哪里{A}？答：」→ 地点；WHETHER「…{S}是否在{P}{A}？答：」→ 是。
  - WHETHER 全真事实 → 是；另设 1/4 事实为假版本（动作否定「没有{A}」）→ 否，防「是否→恒是」退化（假事实行 WHERE/WHO/WHAT 仍按真事实问）。
- few-shot 前缀：4 行演示（每模式一行），填充词与测试集不相交（爷爷/奶奶/下棋/看书/浇花/教室/操场/菜园）。
- 疑问词位 span 用 offset mapping 定位；CROSS 映射：谁↔什么，哪里↔是否。

## 方法

复用 P5ae forward_capture（逐块裸嵌入重置机器 + 答案行注意捕获），reset blocks {2,4,6,8}，读出=末位 logits。臂：
- NAT；QSELF（疑问词位→自身裸嵌入）；QCROSS（→配对疑问词裸嵌入）；PLACEBO（事实句动作 span→自身裸嵌入，非特异扰动对照）。
- 指标：acc_own（臂内本模式候选集限制 argmax 正确率）；follow_cross（QCROSS 后联合 16 候选 argmax 落入**注入模式**期望答语的比例）；mode-dist（联合 argmax 的模式分布）；reset_effect（答案行注意最大变动，机器门）。

## 判决门（预注册）

- min_mode acc_own(NAT) < 0.85 → FLOOR-WEAK 不进账本。
- reset_effect ≤ 0.01 → MACHINERY-FAIL 不进账本。
- 承载：follow_cross ≥ 0.30 且 follow_cross − follow_placebo ≥ 0.15 → **QWORD-KEYSIDE-CARRIER**；follow_cross < 0.10 → **QWORD-KEYSIDE-NEGATIVE**；其间 → QWORD-MIXED。
- 语境化后缀：acc_self(QSELF) < acc_own(NAT) − 0.10 → +CONTEXTUAL（模式条件化需早块语境加工）；否则 +CONTEXT-FREE（裸嵌入词类特征足够，与 P5ah 词类级图像平行）。

## 通过/失败动作

通过：MEMO Phase 3904；若 CARRIER 成立，下一 phase 做疑问词承载窗逐块细化与 query 侧对称检验（P5aa 迁移）。失败：按门限述限定命题；若 FLOOR-WEAK，材料重构（答语换选/模式改写）后重新预注册。

## 风险与硬伤（预登记）

GLM 分词器对答语首 token 唯一性有断言兜底（selftest 验证）；few-shot 泄漏已用不相交填充词控制；QSELF/QCROSS 同时擦除语境加工与位置信息（裸嵌入重置保留词位身份+位置编码——rope 仍在；注：裸嵌入+原位置，P5ae 同构）；PLACEBO 动作 span 与 WHAT 答语同词（事实句首次出现 vs 问句，位置不同）——WHETHER 假事实行的动作否定词「没有」使 PLACEBO span 与候选词不同形，注记为次要混淆；单 seed。
