# P4367 PREREG v1 — 质心轴 vs 类对连接轴关系检验（2026-12-16 22:14 冻结）

## 0. 查重

受信中心查询：类词族质心轴（P4156 mean-delta 口径）与类对连接轴
（P4364 定理级结构）的同材料关系检验为本项目首次登记
（v3.50 开放问题 5）。零 GPU：全部用 P4314 冻结 states（qwen/gemma，
读出态类词族材料，P4156 同型材料的 qwen/gemma 版）离线计算。

## 1. 问题

P4156 质心轴充分性（注入族 mean-delta 轴可改写行为）与 P4363/P4364
类对轴吸引子（大剂量沿主轴塌缩到端点类）是否同一对象？同材料判据：
PCA1（类对轴）与 pooled mean-delta（质心轴）的余弦。若高对齐，两线
合一（质心轴充分性=沿类对轴的受控位移）；若正交，为两个分离机制。

## 2. 材料（冻结复用）

- P4314 states_{qwen,gemma}.npz：H_r/H_d (1248, dim) 读出态；
- 行结构：build_pairs(build_entities()) 确定性重算（P4314 口径，
  ks/kd 索引脚本 lines 210-213 同法）；
- P4319 source_subspaces 冻结 U_src（锚）。

## 3. 设计（零 GPU）

1. **锚**：重算 D=Hd−Hr 的 PCA3 与冻结 U_src 逐轴 |cos|≥1−1e-6。
2. **质心轴构造**（P4156 口径）：pooled_mu=D.mean(0)；pair_mu_p=
   每类对 (ks,kd) mean delta（6 个）；单位化后比较。
3. **主检验**：cos(PCA1, pooled_mu)（qwen/gemma 分开）。
4. 登记性：cos(PCA1, pair_mu_p) 6 值谱、pair_mu 间互 cos 矩阵、
   pooled_mu 在 PCA3 子空间的能量份额、|pooled_mu| vs 平均逐对
   |delta| （质心抵消率 =1−|mean|/mean|·|）、PCA1 能量占比。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-ALIGN（主门）**：cos(PCA1, pooled_mu)：
  - ≥ 0.80 → **CENTROID_IS_PAIR_AXIS**（两线同对象：质心轴充分性
    与类对轴吸引子为同一几何对象的受控/极端两端）
  - < 0.50 → **CENTROID_PAIR_SEPARATE**（分离机制）
  - 其间 → **CENTROID_PAIR_PARTIAL**
- 双判据防简并：附 pooled_mu 抵消率与能量份额登记；若 pooled_mu
  范数 < 全场平均 delta 范数的 5%（严重抵消），主门降级为登记性
  并判 ATTRACTOR_DOMINATED（质心近乎抵消、轴由类对不平衡主导）。
- 判决名：CENTROID_{IS_PAIR_AXIS|PARTIAL|SEPARATE|DOMINATED}。

## 5. 失败动作

冻结文件缺失/形状不符 → 中止；G-ANCHOR 失败 → 中止。全部数值
（含谱与矩阵）入 report；先落盘 raw 再判决。
