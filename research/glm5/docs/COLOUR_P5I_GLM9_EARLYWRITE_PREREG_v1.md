# COLOUR_P5I_GLM9_EARLYWRITE_PREREG_v1

Phase 3870。P5e（3865）判决 WRITE-NEUTRALIZED（L20-30 span V 搬运无效）后的
预言检验：若颜色内容写入发生在早期块（<L20，v5 写入段修订版），则 L4-L18 的
span V 替换应产生真源特异 flip；若早期也全无，则写入段概念重构为
**残差流直连**（span 位置的 H 本身携带内容，深层注意力按位置读出，无需
「写入」过程）。

## 冻结协议

- 模型/材料/机器：与 P5e 完全一致（P3m 材料 198 对，P5e
  capture_v_kv/run_v_patch，V-only 臂 QK 不变）。
- 窗：{L4, L8, L12, L16}（早期带；P5e 已测 L20-30 全负作对照）。
- 臂：V@asked（真源）+ V@mism（错配源 perm_global）。KV 臂只在 L12 跑
  （P5e KV@L24 flip 0.005 的早期对照）。
- 评分：P5e score_arm 同构（Δmargin/flip，198 对）。

## 判决门（冻结）

- **EARLY-WRITE-CONFIRMED**：某早期窗 adj = (med_V − med_mism)/sd_mism ≥ 3
  且 flip_V@asked > flip_mism 且 flip_V ≥ 0.1 → 写入段在早期，
  v5 写入段修订版成立；报告最早有效层。
- **EARLY-WRITE-ABSENT**：全部早期窗 flip_V < 0.1 且 adj < 3
  → 注意力 V 通道在所有层都不是颜色内容载体；写入段概念重构为
  残差流直连（span H 被深层按位置读出）。
- **EARLY-WRITE-PARTIAL**：中间地带（如 0.1 ≤ flip < 阈值组合）如实并列。

## 预算

4 窗 × (capture 1 + 2 臂) + L12 KV 1 ≈ 13 forward 组 × 198 行，
GPU ≈ 30 分钟。
