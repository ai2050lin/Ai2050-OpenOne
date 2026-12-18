# P4406 PREREG v1 — 方向级落类分裂决定因子（SPLIT决定子检验）

冻结时间：2026-12-17 01:02 ｜ GPU：零（P4370 raw 复算+置换） ｜ 目标相位：P4406

## 背景与动机

- P4405 定案：双峰=方向级落类分裂（1−maxfrac）+实质句×方向交互调制。遗留问题：为何有些方向分裂度 0（集中）有些 0.43+（分裂）——分裂度的方向级决定因子。
- P4375 工具移植：五件几何特征（axproj_max/axproj_sum/pair_cos_max/u_inplane/dose_dir）曾对 acc78 全败（|ρ|<0.35）。

## 数据与定义（零 GPU）

- split：per (si,k) 1−maxfrac（P4370 c8 valid 行落类直方图）
- 几何特征：P4375 五件（方向 u 重建 rng 43700+si*100+k，U_src/pair_axes 同款）
- 句箱 KL：per-dir 50·Σ_b n_b·KL(p(class|bin b)‖p(class|dir))（margin 步内三分位箱，箱 n>5 才计）
- 置换校准：方向内置换箱标签，每方向 50 rep，rng seed 4406

## 同义反复守卫（勘察触发记录）

- 候选特征「落类熵」=1−maxfrac 的单调重述（f_ksent placeholder 实为落类 ph 熵），**弃用不入门**
- margin_std 部分相关（qwen 0.318 贴边/gemma 0.113 败）——登记不入门（跨模型不稳）

## 门（标定来自 2026-12-17 01:00-01:01 勘察）

| 门 | 定义 | 冻结判据 | 标定值 |
|---|---|---|---|
| G-GEO-FAIL | 五件几何无特征同时满足 \|ρ\|≥0.36 且 p<0.01（双模型） | 分裂度无几何决定子 | qwen max\|ρ\|=**0.2053**；gemma u_inplane −0.3510 贴边但 p=0.0489>0.01 |
| G-KL-STRUCT | rho(KL, split) ≥ 0.35（双模型） | 分裂=句箱结构化交互驱动 | **0.6394**（p=8.2e-5）/ **0.7494**（p=8.0e-7） |
| G-KL-PERM | KL obs med/null med ≥ 5 且 KL>null q95 方向数 ≥15/32（双模型） | 结构化非伪影 | obs med **6.8/3.5** vs null **0.6/0.2**；超 q95 **20/32、18/32** |

## 判决表

- 三门组合 → **SPLIT_INTERACTION_STRUCTURED_NO_GEO**（分裂=句箱结构化交互驱动，无几何决定子）
- G-KL-STRUCT 败 → SPLIT_NO_GEO_NO_STRUCT
- G-GEO-FAIL 败 → SPLIT_GEO_PREDICTOR

## 锚（round4；KL/置换量 round1）

- A1 qwen 几何 max|ρ|=**0.2053**（axproj_max）；gemma max|ρ|=**0.3510**（u_inplane，p>0.01 不入门）
- A2 rho(KL,split)=**0.6394/0.7494**
- A3 KL obs med=**6.8/3.5**（round1）
- A4 null med=**0.6/0.2**、q95=**3.8/3.0**（round1，seed 4406）
- A5 超 q95 方向数 **20/32、18/32**

## 方法学守卫

- 同义反复守卫前置执行（落类熵候选触发弃用——勘察-冻结分离纪律）
- KL 与 split 的代数耦合声明：split=0 强制 KL=0（点分布），KL 是 split 的结构化上界量；置换校准区分「箱间差异真实」vs「边际分裂的代数必然」——G-KL-PERM 门测前者
- 双峰关联对象 acc78（P4378 冻结）与本轮 split 均为方向级量，句箱标签置换在方向内保持边际
