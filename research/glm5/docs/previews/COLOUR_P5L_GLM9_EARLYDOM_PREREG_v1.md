# COLOUR_P5L_GLM9_EARLYDOM_PREREG_v1

Phase 3873。P5i（3870）硬伤②补测：早期（L2-L16）asked-span 注意量剖面，
分辨「早期 V 替换无效」的两种机制——①**没被读**（早期 dom≈背景噪声，
读出晚于任何写入窗口）；②**读了非颜色**（早期 dom 与 L24 相当但内容
替换仍无效→门控/定位非内容载运的证据更强）。

## 材料与协议（冻结）

- 材料 = P3i/P5c 同款 gen_material_v2()（264 行，颜色单对象家族），
  与 P5c Pass A 的 dom 剖面（L24 asked mass 0.0838）直接可比。
- 捕获块 {2,4,6,8,10,12,14,16,18,20,24,32,38}（P5c 机器复用，
  last-row attention probs，(n, heads, width)，左 padding 列偏移已内建）。
- 每块三个量（行×头平均）：
  1. asked_mass[b]：各行**自身 ask 属性**的 value span 质量；
  2. rand_mass[b]：等长随机 span 质量（rand_span_machine 同款）；
  3. contrast[b]：行级 asked−rand 中位数（选择性）。
- 内部一致性锚：asked_mass[24] 与 P5c report 的 0.0838 相差 >20% →
  机器异常，判决不进账本。

## 判决门（冻结）

- **EARLY-DOM-ABSENT**：L2-L16 全部块 asked_mass < 2×rand_mass 且
  asked_mass < 0.5×asked_mass[24] → 「没被读」分支：读出晚于写入窗口，
  早期块根本不看词位——写入段概念的否定进一步坐实。
- **EARLY-DOM-PRESENT**：L2-L16 某块 asked_mass ≥ 0.5×asked_mass[24]
  且 ≥ 2×rand_mass → 「读了非颜色」分支：早期已在读词位但 V 内容
  替换无效——结构门控解释权重上升。
- **EARLY-DOM-MIXED**：其余 → 两分支证据并存，如实并列。

## 硬伤预登记

①dom 质量=头平均的绝对量，头间异质性大（P5c 锁定头 6.6-15.3σ 只占少数
头）——补充报告 max-head 剖面；②捕获只测 last position（答案位），中间
位置的早期读出未测；③观察性证据（E1），不能单独定位因果。
