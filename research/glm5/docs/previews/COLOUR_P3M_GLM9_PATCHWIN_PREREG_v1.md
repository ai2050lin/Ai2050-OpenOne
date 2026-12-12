# COLOUR_P3M_GLM9_PATCH_WINDOW_SCAN_PREREG_v1

Phase 3855 ｜ E2（干预）｜ GPU GLM-9B ｜ 依赖：P3l（3854）管线与判据机器、P3i（3851）材料

## 0. 动机

P3l（3854）证明 L20 色子空间坐标行为绝缘（Δflip 0.031<<门、翻转 0/198、真实=错配）。
P3850 层间齿轮模型预言「行为承载」若存在应在发射层特异映射附近。本轮把同一 patch 协议
沿深度扫描，定位承载窗是否存在——这是「骨架-扰动分离」因果面的第二测点。

## 1. 对象定义（冻结）

- 材料与配对：完全复用 P3l（66 items、198 对反事实源、K_PRIMES=(1,4,7)、P3i v2 措辞）。
- 扫描窗 W = (20, 24, 30, 36, 38)（block 输出；L20 为 P3l 锚点复测）。
- 每窗子空间：V_b = 该窗臂内中心化 11 色质心 SVD 右奇异 10 维（P3l `colour_space` 机器）。
- patch 向量：Δ_b = V_b V_bᵀ (h_src^(b) − h_orig^(b))；α=1.0。
- 对照（每窗）：mism@1.0（错配源，同窗子空间）、rand@1.0（Haar 10 维随机子空间）。

## 2. 判据（形状+倍数，禁绝对差阈值）

Stage 1（扫描，每窗）：
- 读出：colour-token logits；Δflip = [score(cj)−score(ci)]_patch − […]_baseline（P3l 口径）。
- adj_w = (med_color − med_rand) / sd_rand；gain_w = med_color − med_rand。
- 过门条件（任一窗）：adj_w ≥ 3 且 gain_w ≥ 0.5 且 flip_color > max(flip_mism, flip_rand)。

Stage 2（预注册规则，非自适应）：
- 若 Stage 1 存在过门窗：取 adj 最大窗 W*，补跑 α∈{0.5, 2.0} 剂量；若剂量单调
  （P3l `dose_monotone`）且 flip@1.0 > controls，判 **CARRYING-WINDOW-L{W*}**。
- 若无窗过门且 gain 单调随深度上升且 gain_38 ≥ 2× gain_20：判 **GRADIENT-NO-GATE**（D16 如实）。
- 其余：**INSULATED-ALL-WINDOWS**。

## 3. 判决语义

- CARRYING-WINDOW：行为承载集中在该窗——「发射层特异映射」因果面成立，齿轮第三层有因果内容。
- GRADIENT-NO-GATE：承载随深度渐增但不达门——分布式编码的连续份额，无离散开关。
- INSULATED-ALL-WINDOWS：全深度单子空间 patch 无力——行为需多子空间联合（与 E3 gain 载体
  cap50≈3% 一致），预算-效应曲线列为后续。

## 4. 工程纪律

- Pass A 一次全前向同时捕获 5 窗末位状态 + 基线 logits（共享基线，跨窗可比）。
- Pass B 每窗独立部分前向（0..b）取源状态；Pass C 每条件 0..b + patch + b+1..39（全序列 KV）。
- selftest 必含：①多窗状态捕获形状/对齐；②patch/Δflip/dose 机器（P3l 复用）回归；
  ③扫描判决函数三分支；④Stage2 触发规则；⑤tokenizer 往返门（GPU smoke）。
- smoke：3 items × 3 K_PRIMES、窗 (20,38)、条件 color@1.0+rand@1.0。
- freeze 后改动重走四段（.bak 留档）；链式每段独立查退出码。
