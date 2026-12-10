# P3j 预注册：骨架/扰动场三因子分解（属性×层×ask）v1

## 0. 冻结信息
- Phase: 3852；类别 E1（剖面）；零 GPU，复用 P3i（3851）材料
- 材料: tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect/activations.npz
  （264 行 = 66 组合×4 问法；H_L0..H_L40 末位 fp32 + LOGITS）+ meta.jsonl
- 脚本: tests/gpt5/unaided_colour_p3j_glm9_threeway.py

## 1. 研究问题
骨架-扰动分离（P3850）预言：属性构型（骨架）跨 ask 条件保守、中层已成型；
ask 条件化是小扰动（~5% 余弦）而非重写。本轮在多属性高秩材料上把这个预言
分解为属性×层×ask 三因子剖面，并给出可证伪判决。

## 2. 三个测量（冻结）

### M1（主判）：color 构型跨 ask 配对余弦保守性
- 对每层 L∈[0,39]、每对 ask (a,b)（4 问法 6 对）：
  - 臂内取该 ask 的 66 行，按 11 色求质心，臂内中心化 → Ca_c, Cb_c（fp64）。
  - 配对余弦 = mean_k cos(Ca_c[k], Cb_c[k])（同色 k 跨 ask 的方向对应）。
- 剖面统计量 m1(L) = 6 对均值。
- 零分布 N1（仅在门层 L20、L39 计算，n=200）：臂内置换 color 标签
  （破坏标签-方向对应，保持行内容与类计数），同法计算。
  注：子空间重叠类度量对行内分布式信号不敏感（置换质心仍是信号子空间的
  凸组合，null≈real），故主判不用子空间重叠；后者降为描述性剖面 m1b。
- **门（形状+倍数，禁绝对阈值）**：adj = (m1 − mean(N1)) / sd(N1) ≥ 3
  且 (m1 − mean(N1)) ≥ 0.05，在 L20 与 L39 两点。
- 判决：
  - 两点均过 → **SKELETON-ASK-ROBUST**（骨架跨 ask 保守，中层已成型）
  - 仅 L39 过 → **LATE-LOCK**（骨架发射层才闭合）
  - 均未过 → **ASK-FRAGILE**（ask 重写构型，分离失败）

### M2：逐层方差分解（描述性，无门）
- 每层 L∈[1,40]，平衡设计（11 色×4 ask，44 cell×6 观测）：
  - SS_color + SS_ask + SS_interaction + SS_residual = SS_total（精确可加）。
  - 另做 size×ask（3×4，22/cell）与 texture×ask（2×4）。
- 报告各效应占 SS_total 比例的层剖面。骨架预测：color/size 效应占比
  中层起稳定非零；ask+交互占比小。
- 校准（仅门层）：置换 color 标签后的 SS_color 占比零分布。

### M3：轴序跨 ask 保守
- 每层每 ask 对中心化 color 构型取 PC1 得分（11 色），跨 6 ask 对
  Spearman ρ 均值 ρ̄(L)。零分布同 N1 方案（门层）。
- 预测（骨架）：中层起 ρ̄ 显著高于零分布；发射层分化仅表现为
  M1 重叠下降而 ρ̄ 保持（序保守、坐标架漂移）。

## 3. 交叉验证
- σ2/σ1（P3i 机器，主臂对 color-ask vs combined-ask）全层剖面，
  与 M1/M2 互相印证；P3i 已测 L20=0.290/L39=0.603 须逐位复现（口径贯通检查）。

## 4. 已知陷阱与预防
- fp64 质心；质心臂内中心化先行（DC 伪象，P3e）。
- L0=常数向量，剖面从 L1 起（P3i）。
- 零分布只在门层计算（计算预算），剖面值全层计算。
- 置换保持臂内结构（ask 分层内置换，不跨臂）。
- selftest 必含：①强骨架-ask 无关场景（配对余弦≈1，门过）；②无属性场景
  （≈null，门不过）；③ask-locked 场景（各 ask 属性子空间不同→配对余弦≈null，
  判决 ASK-FRAGILE）；④平衡设计 SS 可加性恒等式；⑤sig_ratio 秩处理；
  ⑥P3i L20/L39 σ2/σ1 逐位复现。

## 5. 失败动作
- ASK-FRAGILE → 骨架-扰动分离修订：ask 条件重写构型，骨架为
  （属性×ask）联合对象；下轮做 ask×属性构型的因子结构。
- LATE-LOCK → 中层因果检验（任务③）改为针对发射层闭合前的传递窗。
