# P3963 S5/D3 预注册：补偿缺位跨模对照 + CRN 温度维度 + NF4 精度对照 [2026-12-11 13:55]

## 冻结范围
- 脚本：`tests/gpt5/p3963_d3_compensation.py`；模型串行：Qwen3-14B bf16（层流）→ Qwen3-14B-bnb-nf4 → GLM4-9B（单模纪律，同进程内先后 close 再 load）。
- 冻结输入（不重选）：Qwen3 家族=Lstar 6 / top16 / rand16，取自 `tests/gpt5/result/p3962_d2_qwen14_cross/report.json`；GLM 家族=层 4 / energy_order 前 16（3954 协议确定性重算，n8833==8833 断言）/ RAND16=eo[64:] seed 39631。材料=NEUTRAL 32 句（两模型同文）+ NP32 前缀实体 64 行（CRN 用，Qwen tokenizer）。
- 冻结锚点：GLM d(KO16)=−0.1078（3954/3959）；Qwen d(KO16)=+0.0993、d(KO4)=+0.1958（3962）；GLM CRN 特异性参考 92% vs 28%（3960，不同模型仅作方向参考）。

## R1 补偿扫描（两模型同协议）
- 臂 NAT/KO16/KO16RAND，teacher-forced 前向；捕获每块 post-attention 残差态 pp 在 pos0 列（左填充判据 `(pos==0)&vb`）。
- D(l) = ‖mean_KO(l)−mean_NAT(l)‖₂ / ‖mean_NAT(l)‖₂；D_R(l)=RAND 同式。C = (D_peak − D_final)/D_peak，peak 取 l ∈ [L*+2, L_max−1]。
- 门：
  - G-D3a（GLM 补偿回撤）：C_GLM ≥ 0.25。
  - G-D3b（Qwen 补偿缺位/更弱）：C_Qwen < C_GLM。
  - G-D3c（噪声地板）：两模型 D_R_final ≤ 0.05。
  - G-D3d（GLM loss 锚复现）：本协议 d(KO16) 落 −0.1078±0.03。
- 度量 C 为新指标无 pilot，阈值按方向性宽门预注册；未中则描述性登记，不回调阈值。

## R2 CRN 温度维度（Qwen3，T=0.7 共享 Gumbel 流，3960 协议 port）
- 臂 NAT-T0.7 / KO16-T0.7 / KO16RAND-T0.7，64 行，greedy→采样 24 新 token，rng 每臂 SEED 重置。
- 门：G-D3e div(KO16)−div(RAND) ≥ 0.30；G-D3f div(KO16) ≥ 0.5；G-D3g gen_ce(KO16) ≤ NAT + 0.15（3960 采样端代价参考 +0.124）。

## R3 NF4 精度对照（Qwen3-14B-bnb-nf4，bitsandbytes 0.50.2 已装）
- NAT/KO16 中性 loss（KO 经 mlp 补丁实现，等价 HH 清零）；门 G-D3h：d_NF4 > 0（与 bf16 方向一致）；|d_NF4 − d_bf16| 描述性报告。

## R4 理论文档
- THEORY_DECOMPOSITION_v2.md：Φ_pos0 系数表跨模并列（c₁ 符号按模型、补偿指数 C、转向率、两账分离原则）——由 main 结果落账。

## 失败动作
- R1 门未中 ⇒ C 指标描述性登记 + 位移曲线全量入 report（不套门硬判）。
- R3 方向不一致 ⇒ 精度敏感性告警入账，bf16 仍为主通道。
- 预算：<60 min；超 3 小时暂停申请授权。

## v2 修正注记 [2026-12-11 14:10]
- smoke v1 发现 G-D3d 协议失配：自实现 loss_forward 的 CE 口径与 3954/3959 冻结锚不同（GLM NAT 4.3759 vs 冻结 4.0336）。修正=GLM loss 锚检查改用 p3955.loss_forward（KO 硬连线 block 4，与 −0.1078 锚同协议）。其余门不变；重走 selftest→freeze v2→smoke v2→main。
