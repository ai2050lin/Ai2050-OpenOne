# P4426 PREREG v1 — SELECTIVE_BIND_EDIT（写瓤保皮）

冻结时间：2026-12-18 04:26（v1）。脚本：tests/glm5/p4426_selective_bind_edit.py。
回应 P4421/P4424 复核的最高优先缺口：**同句双部分的选择性寻址是否存在**。

## 材料（脚本内冻结，全部确定性）
- 实体：P13.ENT6 六实体；典型色 P13.TYP18。
- 三类上下文（共 17 条，西瓜 ctxC 与 ctxA 重复故剔除）：
  - A typical：`{e}的皮是{typ(皮)}的，瓤是{typ(瓤)}的。`
  - B swapped：`{e}的瓤是{typ(瓤)}的，皮是{typ(皮)}的。`（语序对照）
  - C red-forced：`{e}的皮是{typ(皮)}的，瓤是红的。`（颜色跟随对照；
    typ(瓤)=红 的实体与 A 重复故剔除）
- 目标色 c*：A/B 中 `黄 if typ(瓤)!=黄 else 黑`；C 中恒 `黄`（c2=红）。
  约束 c* != c2 逐条自检。
- 查询：每条上下文两个后缀 `S+'皮是'` / `S+'瓤是'`，读出末列 5 色词
  logits（P13.COLORS5 单 token 断言）。共 34 查询序列。

## 干预臂（L39 输出端 uniform 残差加法，P4412/P4417 装置）
- A0 zero：恒等锚（逐位断言）。
- A1 part_cond：Δh = d[e,瓤,c*−c2]（states_glm.npz 网格逐(实体,部分)
  色差、状态边际化），正交化去除 ①被保护部分(皮)的 4 个库色差向量
  张成空间 ②实体/部分/状态 12 主效应 SVD 方向（P4417 同机制，冻结
  网格重算）。**残差范数与正交化前后 cos 登记报告**（若塌缩则诚实
  失败）。
- A2 global_orth：P4417 全局 Δh_orth（黑−红边际化+同组正交化）——
  对照臂，预期双部分同动。
- A3 rand：同范数随机方向（seed 4426）。
- A4 logit_bias：无状态编辑；logits 后验加 α·(onehot(c*)−onehot(c2))，
  α=配对等 margin 原则取 A1 的目标 margin 平均变化——**机制无关
  全局偏置基线**（P4424 复核建议）。
- A5 l21_ctx（次要，登记不进门）：Δh 在 L21 输出端注入于上下文末位
  置单点（跨 18 层传播方案，检验寻址是否经注意力流动）。

## 门与判决（全分支合法）
- **G-EDIT**：A1 目标查询（瓤）条件翻转率（基线 argmax=c2 的条目中
  翻至 c*）≥0.5 → EDIT_PASS。
- **G-PROTECT**：A1 保护查询（皮）条件保持率（基线 argmax=c1 中保持
  c1）≥0.8 → PROTECT_PASS（登记，不进判决词）。
- **G-SEL（选择性寻址主门）**：keepP(A1) > keepP(A4) →
  SELECTIVE_OVER_BIAS（状态空间部分条件化方向的选择性超过 logit
  全局偏置）；否则 BIAS_LIKE（全局偏置即可解释，选择性寻址不支持）。
- **G-RAND**：A3 目标翻转 <0.2 → RAND_CLEAN。
- 判决词：`SBEDIT_{SELECTIVE_OVER_BIAS|BIAS_LIKE}_{EDIT_PASS|EDIT_FAIL}_{RAND_CLEAN|RAND_DIRTY}`。
- 行为泄漏（登记 descriptive）：A1 vs A0 在目标查询位的全词表分布
  非色质量变化、部分词/状态词 logits 位移（回应 P4424「G-SPEC 部分
  构造性」批评——本相位用行为级读出重测泄漏）。

## 锚
- A0 零注入与无注入前向逐位恒等（dev==0）。
- 同批重复前向确定性（同批两次 dev==0）。
- 色词单 token 断言；查询序列 roundtrip 断言。

## 诚实边界
- 材料为 6 实体×皮/瓤 小域，不外推全实体；c* 限 {黄,黑}。
- A1 方向来自单部分网格句的状态边际化，迁移到双部分上下文本身
  是被检验假设（非前提）。
- uniform 注入=位置无差别加法；「选择性」由查询位表征内容差异
  承载——若 BIAS_LIKE 则说明选择性需要真正的位置/内容寻址机制
  （A5 次要臂提供传播式对照）。
- stages: selftest(CPU) / smoke(GPU 2 items) / main(GPU)。

## v1.2 修订（2026-12-18 04:34，smoke 后、main 前，非 gate-shopping）
- smoke 显示 α=1 剂量 margin 位移 ~3.3 不足以翻转基线 argmax（P4417
  有效剂量在 6.8-12.7 logit）。新增剂量臂：a1d2=2×Δh_orth、a1d4=4×
  Δh_orth、randd4=同 a1d4 范数随机；A4 偏置 α 改为配对等 margin 于
  a1d4。
- **G-EDIT / G-SEL 主判读改为 a1d4 臂**（keepP(a1d4) > keepP(a4d4)）；
  a1(1×)/a2/global/a5 全部降为登记描述性（剂量响应单调性登记）。
- 门阈值不变（0.5/0.8/<0.2）。
