# P4383 PREREG v1 — 预测① qwen 轴2 塌缩类跨步漂移检验（零 GPU）

## 动机
P4381 预测①：qwen 轴2 均匀剂量臂塌缩类应随句分布漂移。P4380 raw 已落盘 4 步×ax{j}{s}×γ{4,8} hist——零 GPU 直接检验，无需复采。

## 数据
- P4380 raw：`{si}:ax{j}{s}_g8_hist`（每步 valid 行 3 类直方图，n≈140-150/步）与 g4 复核臂。
- 内部对照：qwen 轴0/轴1（纯度 ~1.0 的确定性子轴）应跨步 majority 恒定；gemma ax0+（0.699 部分未定）一并检验。

## 门（预测①，qwen 轴2）
- **DRIFT_CONFIRMED**：g8 臂跨 4 步 majority 类变化次数 ≥2 **且** 跨步 majority 份额均值 <0.7；
- majority 恒定但份额低 → STABLE_MIXED（固定混合态，非漂移）；
- 高份额恒定 → 不可能（与 P4380 纯度 0.46 矛盾，若出现登记为 P4380 勘误）。
- g4 臂平行报告（剂量敏感性）；对照轴（qwen 轴0/1、gemma 纯端点）预期恒定。

## 陷阱（selftest）
1. hist→majority/份额手算；
2. 变化次数计数（相邻步不同即计 1）；
3. hist 行和=valid 数一致性。
