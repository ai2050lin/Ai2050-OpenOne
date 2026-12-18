# P4396 PREREG v1 — MEP THRESH TAU CAUSAL FIT（队列③，零 GPU）

**日期**：2026-12-17 00:16 ｜ **取号**：memo_phase next（4396）｜ **GPU**：零（P4388/P4342 冻结 raw 复算）

## 1. 问题

P4390 定案 qwen ax2+ 份额漂移=基线端点类边际（mep）阈控竞争流失，τ=4 分割 keep 0.957/0.600 为**描述性**分割。本相因果化检验：τ≈4 是真实阈值还是连续竞争函数的便利分割——**阶跃模型 vs 连续 logistic 竞争模型**的拟合/预测比较。

## 2. 数据与模型

- 行集：qwen ax2+ 臂（P4388 raw）ep 组=基线 argmax==1（端点类），mep=基线端点类边际（P4342 base logits 重算），y=keep（干预后落端点类）。池化 4 步 n=230，keep 0.8174。
- **M0** 常数；**M1** 阶跃（τ 网格 0-8 步 0.5 训练集选择+组率）；**M2** 单变量 logistic（keep~mep）=律 2 竞争模型单变量形式（均匀剂量下方向拉力为常量，被截距吸收）。

## 3. 门

- **G-CV-TIE（主）**：5-fold CV（seed 4396）总 LL 差 |LL(M1)−LL(M2)| < 5
  （标定：M1 −87.54 / M2 −88.08，差 0.54）⇒ τ 描述性分割定案。
- **G-AIC-TIE**：|ΔAIC| < 2（标定 M1 176.68 / M2 176.72，差 0.04）。
- **G-TAU-STABLE（登记性）**：5 折训练集 τ* 全部==4.0（标定 5/5）——分割位置本身跨折稳定。
- 次级登记：Spearman ρ(mep,keep)=0.4189 成对 bootstrap 95% CI；step2 完全分离（斜率爆炸 24.85）登记为该步 mep 完美决定 keep 的退化拟合。

## 4. 判决

- G-CV-TIE 过 → **`TAU_DESCRIPTIVE_TIE`**（τ 是描述性便利分割；连续竞争模型与阶跃在本数据量下不可区分，禁引用「真实阈值 τ=4」）。
- M2 优 ≥5 → `TAU_CONTINUOUS`（竞争连续）；M1 优 ≥5 → `TAU_THRESHOLD_REAL`（阈控真实）。

## 5. 锚

- A1：ep 组 n=230、keep 0.8174（round4 复算 dev ≤5e-5）。
- A2：τ=4 分割 keep 0.9571/0.6000（与 P4390 冻结读数一致，dev ≤5e-5）。
- A3：bootstrap 成对重采（联合索引，P4388 教训），CI 复算两次 dev=0（同 seed）。

## 6. 纪律

- report 含逐步全表+CV 折表；判决措辞区分「拟合等价」与「机制阈值」。
- PREREG sha 冻结于脚本 PREREG_SHA。
