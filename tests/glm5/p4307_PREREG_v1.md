# P4307 PREREG v1 — 类词槽主效应方向 vs unembedding 类词行 cos（零 GPU）

冻结时间: 2026-12-16 12:34 (CST)
父相: P4284/P4305/P4306（k 槽主效应三模型最大槽）；旧账④（P4284 时立项）
输入（全部已冻结在盘，不重算不重采）:
- tests/glm5/result/p4284_element_factorial/vectors.npz（mains_k, glm 9b）
- tests/glm5/result/p4305_qelem_factorial/vectors.npz（mains_k, qwen 14b）
- tests/glm5/result/p4306_gelem_factorial/vectors.npz（mains_k, gemma 4b）

## 1. 问题

类词槽 k 是三模型最大主效应槽（.491/.538/.234）。该主效应方向的读出端
身份未检验：类词槽写入方向是否直接对接 unembedding 中类词 token 行
（AX6 读出竞争的写入端身份）？

## 2. 对象与参考向量（冻结）

- mains_k[L, w]：w∈{水果, 动物, 家电}（index 1/2/3；index 0='一种'为
  基线槽不进入检验）。
- 参考向量 ref_w = unembedding 中类词全部 token 行的算术均值
  （多 token 词取均值；单 token 即该行）；另登记首 token 行 cos 作
  敏感性对照。glm/qwen 读 lm_head.weight（untied）；gemma 读
  embed_tokens.weight（tied）。
- per-layer cos（f64）全层曲线；主读数 = late 带（各模型 P4306 冻结带：
  glm/qwen L30-39，gemma L24-33）中位数。

## 3. 门（冻结）

- G-CLASSDIR（逐模型）：late 中位 cos ≥ 0.3 → READOUT_ALIGNED；
  < 0.3 → DIVERGED。双分支合法；0.3 为无先验弱门，登记其任意性。
- 显著性参照臂：100 个固定 seed 随机 token 行均值（seed 4307）的
  late cos 分布 q95——主效应 cos 需 > 该模型 rand q95 才算结构信号
  （防「任意方向也能对上」伪迹）。
- 三模型联合判读：≥2 模型 ALIGNED 且过 rand 臂 → KDIR_CROSS_ALIGNED；
  全 DIVERGED → KDIR_CROSS_DIVERGED；混合 → KDIR_CROSS_MIXED。

## 4. 已知限制（预登记）

- mains_k 来自 ANOVA 主效应（相对总均值的方向），非配对差方向；
  与 P4284 A1 配对口径的差已在原相登记为 descriptive 一致项。
- 类词 token 行身份 ≠ 类词「概念」读出（可能是多 token 复合）；
  首 token 行对照部分缓解。
- 均值行参考与主效应方向的对齐可能被「类词在句尾的下一词预测」混杂
  （句号/终止符预测）——登记，rand 臂不控制此混杂，解读限定。
