# P6T_CAT_VALLEY_PREREG_v1

Phase 3929 — P6t cat 双峰谷（L14-18）归属：上下文抹除 vs 词内计算自沉（任务②收官）。

## 背景
- P6f：cat 位类几何双峰（L2 峰 0.9275 → L14-18 谷 0.6775 → L24-32 回升 0.9074，16 l1 标签口径）。
- P6o：bare 组级=0.25（无结构）、L2 上下文组级待算；cat L2 早峰=前 2 层计算构建。
- P6q（3927）新机制：实体几何的 FULL「晚窗爬升」=上下文压制衰减后的恢复，非新计算。**同型假说迁移到 cat**：双峰的谷=上下文压制期，回升=恢复？
- 未决：谷是上下文把 cat 几何压到词内计算终点之下（主动抹除），还是词内计算本身在 L14-18 自沉？

## 设计
- **ISO-CAT**：prompt=cat 词本身（16 行），capture L2..38 步 2，entity_mean=全 token，标签=4 组（组内 4 词；P6o 口径，bare 组级 0.25 为参照）。
- **FULL-GROUP**：P6c 材料 1088 行（复用 p6f.build_rows/spans_of/cat_spans_of 材料，捕获改 p6h.capture_fixed），cat_rows（probe 类∈16 类表）cat-span entity_mean，标签=组标签（probe 类所属组，4 组），逐层 r_cat_group。
- 对照链：bare 组级 0.25（P6o 冻结）→ ISO-CAT 剖面 → FULL-GROUP 剖面。

## 判决门（先固定后跑）
- iso_valley_dip = iso 平台期均值（L8-28 去谷层 L12-20）− iso 谷均值（L14-18）。
- full_supp_valley = iso 谷均值 − full 谷均值（正=上下文压到词内之下）。
- **VALLEY-CONTEXTUAL**：full_supp_valley ≥ 0.05 且 iso_valley_dip < 0.05 → 谷=上下文主动抹除（词内计算无谷）。
- **VALLEY-SELF**：iso_valley_dip ≥ 0.05 且 full_supp_valley < 0.05 → 谷=词内计算自沉。
- **MIXED**：两者都过门。
- 次级：L24-32 回升相对 iso 的差（回升=恢复还是超越）；早峰（iso L2-4 vs bare 0.25）——词内计算是否单独建成早峰。

## 纪律
- r_between 4 组标签（每类 4 点，非平凡）；capture 自检门；冻结数字只读；门跑前固定。
