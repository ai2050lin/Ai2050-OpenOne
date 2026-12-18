# P4315 PREREG v1 — CONF3×PCA3 主角度 + LOO-PCA 泛化（零 GPU）

冻结时间：2026-12-16 14:20（CST）。输入=P4314 states npz（冻结）+P4305/P4306
vectors（冻结）。判决模板 `OVERLAP_<deg>_<LOOPASS|LOOFAIL>`：
- G-OVER：CONF3 与 PCA3 平均最小主角度 <20° → 两子空间实质重叠（P4314
  MINFAIL 的几何解释确证）。
- G-LOO：类对分组 LOO（5 组拟合 top-3 PCA，留出组 swap）平均翻转 ≥0.50 →
  低维子空间跨类对泛化（非类对特异）。
- 登记项：delta top-3 能量占比（低维集中度量化）。
