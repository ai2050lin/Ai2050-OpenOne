# P4418 PREREG v1 — SAE 列去重辅助损失（encoder 行簇拥假说检验）

冻结时间: 2026-12-18 03:08 · 立项人: 用户授权（12-18 03:03「按顺序完成以上任务」，SAE 修复三项之①）
改号说明: 原拟号 P4417 已被 OBJECT_ATTR_EDIT（12-17 17:53 先到先得）占用，改 P4418。

## 背景
SAE C 段三轮（P4409 C1 0.8030 / C2 0.6113 / P4416 ×4 复训 0.8043，8192→实为 width 16384×2560 / k=64）均 RECON_FAIL。
P4416 否定假说 A（预算：×4 增益 +0.0013≈0）。
判决前直接测量（result/p4418_baseline_anchors.json，sha 4f643540，300k 随机对 seed 4417）：
- **decoder 列余弦极低**：C1 mean 0.0007 / q99 0.0549；合格 D 段 mean 0.0012 / q99 0.0723——**decoder 列平行塌缩否定**。
- **encoder 行余弦 C1≫D**：C1 mean 0.3238 / q95 0.5330 / frac>0.2 = 0.8206；D 0.2173 / 0.3724 / 0.5438。
→ 假说 C 精化为 **encoder 行簇拥**（多行同向 → 字典有效容量浪费）。

## 假设（可证伪）
H18：给 inactive 特征辅助梯度可降低行簇拥并提升 recon。
- G_RECON 过 + 行余弦降至门内 → 强支持；G_RECON 过但余弦不降 → recon 瓶颈在别处（假说弱化）；G_RECON 败 → 否定，接力 P4419/4420。

## 干预（单变量 vs P4409 C1：仅加 aux loss）
OpenAI TopK 论文式辅助重建损失：
- inactive 特征按预激活取 top **k_aux=64**（索引 detach），decoder 列重建残差 r = x−x̂_main（r 为 detach 目标，激活保留梯度）；
- **L = L_main + (1/8)·L_aux**；
- 其余与 P4409 C1 逐项相同：width 16384 / k 64 / batch 2048 / seq 512 / lr 3e-4 / steps 16000 / SEED 4409 同数据序 / 每步 decoder 列范数重归一 / 评估 8192 行 held-out。预算=原 C1 同步数。

## 门（冻结）
- **G_RECON**: recon_var ≥ 0.85
- **G_DEAD**: dead < 10%
- **G_ENCCOS**: encoder 行余弦 q95 < **0.45**（校准锚 C1 0.533[FAIL] vs D 0.372[PASS] 中点偏松）
- **G_READOUT**: top-8 特征 token 解码非空
- 描述性（非门）：decoder 列 cos / 行 frac>0.2 / top-8 readout 两两 token 轮廓相同位置数 / aux loss 收敛曲线。

## 判决
`SAE_C1_AUX_{PASS|FAIL}_{ENCCOS_LOW|ENCCOS_HIGH}`（G_RECON∧G_DEAD 定前缀；G_ENCCOS 定后缀）。
- PASS+LOW：行簇拥确认，正式字典修复路线开启；PASS+HIGH：修复但机制未知（登记）；FAIL：假说否定。

## 预算与纪律
GPU ≈2.5h。selftest：λ_aux=0 时与 P4409 损失逐位一致；λ 主导测试；k_aux 选择排除 top-k。超时 proposed。门值/判决名冻结后不改。
