# P4320 PREREG v1 — 规模梯度第三点：qwen3-4b（族内）+ qwen2-7b（跨代）
# 全槽析因账本（2026-12-16 14:29 冻结）

## 1. 命题

P4284（glm 40L）/P4305（qwen14 40L）/P4306（gemma4b 34L）确立了「全槽析因
账本」形态与规模梯度两点趋势（主效应占比 4b gemma 0.413 < 9b glm 0.69 ≈
14b qwen 0.71，但模型族与规模混杂）。本相在 qwen 族内补两点：

- **qwen3-4b**（36 层，族内 4b↔14b 同族对照）
- **qwen2-7b**（28 层，跨代架构对照）

**H1**：主效应占比随规模上升（k 槽主导、eff_dim 低维、账本加性 ADDITIVE_FIELD
或弱齿轮），第三点落入既有梯度趋势或揭示族内/跨代分化。

## 2. 设计（P4305 口径逐字移植，P4306 锚弱化先例）

- 材料：{量词}×{实体}×{系词}×{类词} = 4×13×4×4 = 832 句（同一网格逐字）。
- 采集：全层末列 fp32（qwen pre-norm 循环，qwen2 无 q_norm/k_norm 同款循环）。
- 分析：A1 配对主效应（token 长度分层）+ A2 分带能量账本（全格守恒）+
  A3 残差全格重排置换 null（2000 次，seed=4320）+ A4 加性恢复 + A1 方向集
  （eff_dim）。
- **A5/G-AXIS = NA**（4b/7b 无 P4246 strip_axes 冻结轴谱；P4306 先例）。
- **G-ANCHOR 弱化 = G-A0 bit-repeat + material roundtrip + dims 断言**
  （P4306 先例；无 gemma 式角度矩阵锚）。
- 层带重划分（层占比对齐 qwen14 17/13/10=42.5/32.5/25%）：
  - qwen3-4b（36 层）：early 0:15 / mid 15:27 / late 27:36
  - qwen2-7b（28 层）：early 0:12 / mid 12:21 / late 21:28

## 3. 门（逐字沿用 P4305/P4306）

- G-INTERACT：≥1 对 q999 显著且 ≥10% 总能量 → GEAR_DETECTED，否则
  ADDITIVE_FIELD。
- G-QE：qe 交互占比 > qk（可证伪预测）。
- 结构标签：交互占比 ≥0.40 → INTERACTION_HEAVY；主效应占比 ≥0.60 →
  DOMINANT；否则 MIXED。
- 判决：ELEMFACT_{struct}_GEARS{N}_AXIS_NA（per model: Q4B/Q7B）。
- 规模梯度主读数：frac_main['k']、frac_main_total、frac_int_total、
  k 槽 eff_dim（late band）——与 P4284/P4305/P4306 三点并表。

## 4. 预算

GPU 串行：先 qwen3-4b 后 qwen2-7b（同一台机一次一模型）。采集估
<10 min/模型，分析（置换 2000×6 对×3 带）估 ~25-30 min/模型，总计 <1.5h
（≤3h 直跑）。产物 states/vectors/inter_band/report 均落盘（先落盘纪律）。

## 5. 风险登记

- qwen2-7b 分词与 qwen3 可能对实体/类词切分不同 → token 长度分层配对自动
  处理；material roundtrip 断言兜底。
- 28 层 late band 仅 7 层，账本分带统计功效略降（登记，不改门）。
- bf16 batch 组成敏感（既有教训）→ G-A0 bit-repeat 同批内对照。
