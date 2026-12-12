# P6W_CAT_RECODE_PREREG_v1

Phase 3932 — P6w cat 中窗类→组重编码：信息保留 vs 几何重排 vs 真抹除。

## 背景
- P6f（3910）：cat 位 16 类口径几何中窗深谷（0.93→0.68→0.91）；P6t（3929）：组标签口径无深谷（4 组全程 0.30±，晚升 0.35）。假说：中窗表示把「是哪个类」重编码为「属哪个组」——但 r_between 是聚类结构度量，不能区分「信息保留但重排」与「信息真抹除后重建」。
- 判别问题：中窗 cat-span 状态对 probe 类身份的**held-out 线性可读性**是否保留？

## 设计
- 材料：P6c FULL 1088 行 cat_rows（probe 类∈16 类表），cat-span entity_mean 逐行（entity_mean 逐行=span 内 mean，非跨行）。
- 捕获层：L2/6/10/14/18/22/26/30/38（9 层）。
- 解码：**偶实体训练/奇实体测试**（P5as held-out 纪律），nearest-centroid 余弦分类（训练侧每类质心，16 类 / 4 组两套），无 d×d 解。
- 基线：多数类频率 + 随机打乱标签对照（200 次，p 值）。

## 判决门（先固定后跑；valley=L14/L18 层均值）
- **RECODE-KEEP-GROUP**：acc_group(valley) ≥ acc_group(L2) − 0.05 且 acc_class(valley) ≤ acc_class(L2) − 0.10 → 中窗保留组身份、丢失类身份（重编码定案）。
- **ERASE-ALL**：两者均较 L2 下降 ≥0.10 → 信息真抹除（晚窗为重建）。
- **KEEP-ALL**：acc_class(valley) > acc_class(L2) − 0.10 → P6f 谷=纯几何重排（信息一直在，聚类结构变）。
- 次级：晚窗（L30/38）类解码是否恢复 ≥ acc_class(L2) − 0.05。

## 纪律
- held-out 实体级切分（禁止行级混分）；每类训练点数报告（偶实体≈2/类，n_tr≈544 行）；质心余弦无 d×d；置换 p 固定 seed 39321；门跑前固定。
