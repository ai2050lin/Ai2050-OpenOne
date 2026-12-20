# P4420 PREREG v1 — SAE k=32 对照（L0 稀释假说检验 + D 段对齐）

冻结时间: 2026-12-18 03:12 · 立项人: 用户授权（12-18 03:03「按顺序完成以上任务」，SAE 修复三项之③）

## 背景
C1（k=64, width 16384）三轮 RECON_FAIL；合格 D 段（gemma）用 **k=32**（width 8192, 4×）。k 是两配置唯二的规格差之一（另为 width/模型/层，由 P4419 分离 width）。

## 假设（可证伪）
H20：L0=64 过大稀释重建预算（每 token 强制 64 列）→ recon 上限。若 k=32（width 16384 不变）同步数下 recon 达门 → L0 稀释假说确认；仍败 → 规格三杠杆（预算 P4416 / width P4419 / k 本相）全部否定后，剩余归因转向**模型×层激活分布本身**（qwen3-4b L34 residual 有效维数可能高于 gemma L26），下一步为激活谱分析（零训练）。

## 干预（单变量 vs P4409 C1）
- **k 64→32**（L0 构造性减半，与 D 段对齐），其余逐项同：width 16384 / batch 2048 / seq 512 / lr 3e-4 / steps 16000 / SEED 4409 同数据序 / 每步 decoder 列范数重归一 / 评估 8192 行 held-out。
- 装置 = p4409 冻结管线薄驱动 p4420_sae_c1_k32.py（仅覆盖 K/res/PREREG_SHA）。

## 门（冻结）
- **G_RECON**: recon_var ≥ 0.85；**G_DEAD**: dead < 10%（k 减半下 dead 风险升高，门不放宽）；G_L0 构造性 32；**G_READOUT** 解码非空。
- 描述性：encoder 行 cos / decoder 列 cos（事后计算）。

## 判决
`SAE_C1_K32_{VALID|RECON_FAIL|DEAD_FAIL}`（变体名由 MEMO 标题承载，沿用 P4416 先例）。

## 预算与纪律
GPU ≈2.5h。先落盘再判决。超时 proposed。
