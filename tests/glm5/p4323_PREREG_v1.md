# P4323 PREREG v1.1 — 幅度匹配跨帧注入对照（2026-12-16 15:40 冻结；v1.1 15:42 仪器修正）

> **v1.1 修正登记（15:42，先于任何门值）**：v1 的 mean-of-unit-deltas 轴估计器在
> gemma 上因 directed contrast 对称相消（均值范数 <1e-8 崩溃）不可用；改为
> **PCA1 主轴**（行块 SVD 第一右奇异向量；单轴注入位移 s_r=sign(v·D_r)·d_r·v
> 对 v 的符号不变，SVD 符号约定无影响）。其余臂/门/判决不变。

## 1. 研究问题

P4322 硬伤①：U_F3 注入陈述帧高翻转（qwen 0.93-0.97）可能混杂「F3 delta 幅度大 →
注入位移大」的放大效应，而非纯方向超集。本相以**逐行幅度匹配**分离方向与幅度。

命题（可证伪）：
- **P-S（超集存活）**：把注入位移逐行归一到该行自身 delta 范数后，F3 子空间方向
  在陈述帧上仍高效翻转 → 超集结构是方向性的，非幅度伪影。
- **P-D（混杂成立）**：幅度匹配后陈述帧翻转跌至随机水平 → P4322 G_SPEC 败因
  主要为幅度伪影，超集解释撤回。

## 2. 数据与对象（冻结复用，无重采）

- states/raw：`result/p4319_m2_xmaterial/states_{m}.npz`（H_r/H_d 468×W）与
  `result/p4322_f3_subspace/raw_{m}.npz`（U_F1/U_F2/U_F3/U_P5F3 f32 冻结子空间）。
- 行序同 P4319（帧 fi 0/1/2 × 156）。valid = base argmax==ks（base 重算位级锚
  raw mg_base，atol 1e-4，失败中止）。

## 3. 臂（每臂全 468 行，patch 位移逐行定义）

记 D_r = H_d[r]−H_r[r]，d_r = ||D_r||_2。
- **A_proj_f3**：位移 = d_r · unit(D_r @ P3^T)，P3=U_F3^T U_F3（子空间投影方向，
  幅度=自身 delta 全范数；P4322 的 f3 臂幅度=投影后范数 ≤ d_r，此臂补齐幅度）。
- **A_axis_f3**：位移 = ±d_r · v_f3，v_f3 = PCA1(D[F3 行])（F3 主类对比轴；
  符号经 s_r=sign(v·D_r) 逐行适配）。
- **A_axis_stmt**：同 A_axis_f3 但 v_stmt = PCA1(D[F1∪F2 行])。
- rand 对照：A_axis_rand（seed 4323 随机单位向量，同幅度）。
- 幅度审计（零 GPU，写 report）：各臂位移范数分布（mean/median/max）+ 与 d_r
  逐行偏差（应=0）。

## 4. 门与判决

- G_SURV：flip(A_proj_f3 | F1∪F2, v) ≥ 0.50
- G_DIR：flip(A_axis_f3 | F1∪F2, v) ≥ flip(A_axis_stmt | F1∪F2, v)
- G_RAND：flip(A_axis_rand 池化, v) ≤ 0.10

判决 `NORMCTRL_{SUPERSET_SURVIVES|CONFOUND_PARTIAL|CONFOUND_DISMISSED}`：
- SURVIVES = G_SURV & G_RAND；DISMISSED = ¬G_SURV & G_RAND；否则 PARTIAL。
- 双模型分别判决 + 池化图景；valid<200 加 `_LOWPOWER`。

## 5. 风险与预检

- sign 约定仅用于 A_axis 臂（质心方向无固有符号）；A_proj 无符号依赖。
- selftest：unit/mean 方向构造、逐行幅度恒等、rand 确定性、行序/锚（同 P4322）。
- GPU 量 ≈ 4 臂×468×2 模型 readout-forward，每模型 <1 分钟；串行 qwen 先。
