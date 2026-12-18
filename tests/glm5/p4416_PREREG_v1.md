# P4416 PREREG v1 — SAE_C1_4X（C1 复训 ×4 预算，假说 A 检验）冻结 2026-12-17 17:46

## 命题
P4409 C1（qwen3-4b bf16，recon 0.8030<0.85）的候选归因 A=token 预算不足
（32.78M 观测对 width 16384 字典；C2 交叉=14B 更差→规格级）。本相位在
**其余配置完全不变**下把训练步数 16000→64000（观测 32.8M→131M），
假说 A 的可证伪预测：recon 显著上升并过 0.85 门。若 recon 仍 <0.85，
假说 A 被否定，归因转向 C（列冗余/宽度规格）与 D 段对照分析。

## 配置（与 P4409 C1 逐项相同，仅步数不同）
- 模型 qwen3-4b bf16（本地快照），L34 残差流（hidden 2560，36 层）
- 字典 width 16384 × k=64（L0 构造恒 64），lr 3e-4，batch 2048 token 行
  （seq 512），mu 中心化+decoder 列范数归一，seed 4409
- 语料 wikitext-103-raw-v1 train（D:/AI2050/corpus 两 parquet 分片）
- 装置=冻结脚本 p4409_sae_c_train.py（P4408 已验证管线移植）薄驱动
  p4416_sae_c1_4x.py：仅覆盖 SEGS['c1'] steps=64000、res=
  p4416_sae_c1_4b_4x、治理 PREREG sha=本文件（report 的 prereg_sha 字段
  指向本 PREREG）；报告内 verdict 名沿管线内建 SAE_C1_4B_*（语义相同，
  以本相位的 MEMO 标题 SAE_C1_4X_* 为准）。

## 门（与 P4409 相同，预注册不放宽）
- G_RECON：held-out 8192 行方差解释率 ≥ 0.85
- G_DEAD：dead 特征 < 0.10
- G_L0：构造性 = 64
- G_READOUT：top-8 特征 token 解码非空
- 判决：SAE_C1_4X_VALID / SAE_C1_4X_RECON_FAIL / SAE_C1_4X_DEAD_FAIL
  （对应管线内建 SAE_C1_4B_*）

## 授权与预算
- 预计 ~9.5h（64000 步 @ ~1.9 step/s，C1 实测 16000 步 ≈ 2.4h），
  超 3h 规则——**用户 2026-12-17 17:32「好的，按顺序完成以上任务」
  显式授权**（授权对象=三项任务清单第③项「SAE C 段复训 ×4 预算约 10h+」）。
- 进度日志：脚本每 500 步一行（step/loss/L0/tok/VRAM，约 4.4 分钟/行），
  checkpoint at 3999/7999/63998。
- GPU 串行：P4415 已完成，本相位独占 GPU；完成前不排其他 GPU 任务。

## 失败动作
- recon 仍 <0.85：假说 A 否定，登记 recon(steps) 两点曲线
  （16000→0.8030 / 64000→?），归因转向宽度/列冗余分析（dedup 审计），
  MEMO 判决如实记录，不放宽门。
- 中断恢复：checkpoint 续训不在本相位范围（如实登记中断状态）。
