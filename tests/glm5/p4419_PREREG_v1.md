# P4419 PREREG v1 — SAE width 减半（过完整度稀释假说检验）

冻结时间: 2026-12-18 03:12 · 立项人: 用户授权（12-18 03:03「按顺序完成以上任务」，SAE 修复三项之②）

## 背景
P4416 否定预算假说；P4418 判决前测量（result/p4418_baseline_anchors.json，sha 4f643540）否定 decoder 列平行塌缩，encoder 行簇拥成为焦点。C1 规格 = width 16384×2560（过完整度 **6.4×**）/ k=64；合格 D 段 = 8192×2048（4×）/ k=32。

## 假设（可证伪）
H19：过完整度过高（6.4×）稀释 TopK 重建预算 → recon 上限。若 width 4096（3.2×，向 D 段靠拢）在同步数同 k 下 recon 达门 → 稀释假说确认；仍败 → 否定，剩余杠杆=k（P4420）。

## 干预（单变量 vs P4409 C1）
- **width 16384→4096**，其余逐项同：k=64 / batch 2048 / seq 512 / lr 3e-4 / steps 16000 / SEED 4409 同数据序 / 每步 decoder 列范数重归一 / 评估 8192 行 held-out。
- 装置 = p4409 冻结管线薄驱动 p4419_sae_c1_w4096.py（仅覆盖 WIDTH/res/PREREG_SHA，训练循环逐行复用）。

## 门（冻结）
- **G_RECON**: recon_var ≥ 0.85；**G_DEAD**: dead < 10%；G_L0 构造性 64；**G_READOUT** 解码非空。
- 描述性：encoder 行 cos（锚 C1 q95 0.533 / D 0.372）与 decoder 列 cos（事后从 sae_final.pt 计算，独立脚本登记）。

## 判决
`SAE_C1_W4096_{VALID|RECON_FAIL|DEAD_FAIL}`（沿用 P4416 薄驱动先例：基础名沿用管线命名，变体名由 MEMO 标题承载）。

## 预算与纪律
GPU ≈2.5h（16000 步）。先落盘（sae_final.pt+raw 指标）再判决。超时 proposed。
