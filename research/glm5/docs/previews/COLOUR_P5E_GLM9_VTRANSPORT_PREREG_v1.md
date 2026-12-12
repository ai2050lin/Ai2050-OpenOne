# COLOUR_P5E_GLM9_VTRANSPORT_PREREG_v1

Phase 3865。P5c（3861）判决 ATTENTION-BYPASS，但 L24 阻断 flip 10×（0.303 vs
0.030）未达冻结 margin 门——「部分检索贡献」未结案；v5 三段机制的写入段
「颜色内容经注意力 V 通道写入」仍是推断（dom 峰+锁定头）非直接因果。本轮做
**搬运（replace）而非移除（remove）**：把 asked value span 位置在块 b 的 V 投影
输出替换为反事实源 prompt 对应列的 V 输出，直接检验写入段假说。

## 冻结协议

- 模型：GLM-9B，bf16，kv_bf_glm9.Engine，no_grad。
- 材料：P3m gen_rows（66 originals + 198 反事实 src），ask=color。
- Span 定位：P5c spans_for_row offset mapping，ground_color span（序列坐标），
  列坐标 = seq_idx + (width − n_tok)（左 padding 回归教训，P5c selftest-7）。
- 源捕获：src prompt forward 到块 b（含），捕获其 ground_color span 列的
  v_/k_（GQA 全 kv 头）。orig/src span 均为单 token 颜色词，右端对齐。
- 窗：{L20, L24, L30}（写入段 dom 峰 + 对照）+ sham L38（V-only only）。
- 臂（L20/24/30）：
  1. V@asked：orig asked span 列 v ← src asked span 列 v（真源）
  2. KV@asked：v 与 k 同替换（完整检索内容替换）
  3. V@mism：同操作，源换成 perm_global 错配 src 行（内容错配对照）
- sham L38：V@asked 同操作。
- 评分：P3m 同构 Δmargin = (lg[cj]−lg[ci]) − (base[cj]−base[ci])，flip =
  lg[cj]>lg[ci] 率（替换把 orig 答案向反事实 cj 推）。198 对。
- 零分布：V@mism 臂 sd。

## 判决门（冻结）

- **WRITE-THROUGH**：L20 或 L24 的 V@asked 满足 adj = (med_V − med_mism)/
  sd_mism ≥ 3 且 flip_V@asked > flip_mism → 写入段确认：颜色内容经 V 通道
  单向写入（QK 不变、内容变、行为变）。
- **WRITE-KV-ONLY**：V@asked 不过同门而 KV@asked 过 → 写入需键值协同
  （检索门控与内容绑定不可分）。
- **WRITE-NEUTRALIZED**：L20/L24 两臂均不过 → 注意力 V 通道不是颜色内容的
  载体，v5 写入段假说被否定（修订：写入经更深处理或经残差直连）。
- 辅助：mism flip 应低；sham L38 应弱于 L20/24（写入段特异性）。

## 预算

4 forward 组/窗 × 3 窗 + sham 2 组 + base ≈ 15 组 × 198 行，GPU ≈ 35 分钟。
