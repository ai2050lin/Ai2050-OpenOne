# P3988 / D25 预注册：#4131 参数级终点 + head 补偿↔GAIN3 伤害关系联合判决

- phase: 3988（memo_phase next 取号）
- 背景：#4131=GAIN3 之首（伤害 eff 占 96%），3979 遗留 gate/up 行输入权重分解；
  3986/3987 发现 attention 补偿域（分布式，top5=[14,4,8,5,21] 镜像特异）。
  本 phase 判决：attention 补偿是 GAIN3 伤害的下游应答（级联）还是相对独立通道。

## A 部分：联合干预判决（KO16+MI@1 除非注明，8 loss 臂 + 2 capture）
1. NAT / KO16 / ZERO / MI@1（锚）
2. FGAIN（GAIN3 钳回 NAT hh@38 pos0，复现 d=0.5476/rate 0.6948）
3. FGAIN_CUT5：FGAIN + top5 补偿 head（3987 判定清单 [14,4,8,5,21]）@L37 pos0 置零
4. FGAIN_CUTR5：FGAIN + 对照 head [25,17,31,23,29]（3987 最小正效应 5 head，预注册固定规则）置零
5. CUT5_MI：top5 置零（复现参照，无锚门）
capture：hh@38 pos0 在 NAT / MI@1 / FGAIN / FGAIN_CUT5 四条件下（GAIN3 三单元 dhh 对比）。

### 判决门（main 前冻结）
- G-A：KO16 −0.1078±0.02；MI@1 1.7942±0.15；|ZERO−KO16|≤0.02；rate_FGAIN 0.6948±0.03。
- G-I1（关系判决）：δ=|d_FGAIN_CUT5 − d_FGAIN| ≥ 0.05 → head 补偿与 GAIN3 伤害通道相对独立；
  δ < 0.05 → 补偿为 GAIN3 伤害的下游应答（机制闭环：伤害→补偿级联）。
- G-I2（特异性）：|d_FGAIN_CUTR5 − d_FGAIN| < δ 且 < 0.03 → 效应特异于补偿 head。

## B 部分：参数几何（描述性，无门）
- L38 gate/up 行（fused gate_up_proj，chunk(2) 前半=gate）：
  w_g[4131]/w_u[4131] 的 32 head 块（各 128 维）范数剖面。
- GAIN3 三单元同剖面对照 + #4131 与 OPEN5（7361/13637/11864/722）对照。
- 对齐 caveat：w_g 作用于 LN 后混合空间，head 块剖面是参数事实非严格通路分解。

## 预期
- 若 δ<0.05：机制总图闭环「GAIN3 偏离(伤害) → MLP OPEN5 + attention 分布式补偿(应答)」→ THEORY v4.1 可固化。
- 若 δ≥0.05：attention 补偿有独立功能载荷，THEORY v4.1 记双通道。

## 纪律
smoke → 臂清单核对 → freeze → main → 判决 → MEMO → log。head 清单只从 3987 report 读取，不重算。
