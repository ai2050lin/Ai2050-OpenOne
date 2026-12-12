# P3969 (D8) 第三模型填表：Qwen2-7B 入门协议四件套 — 预注册 v1

[2026-12-11 17:55 取号 3969；冻结 sha 见 tests/gpt5/result/p3969_d8_third_model_freeze.txt]

## 目的

用 NEW_MODEL_ENTRY_PROTOCOL v1.1 四件套测第三个模型 **Qwen2-7B**（Qwen2 架构上一代、
28 层、28/4 GQA、无 q/k_norm、untied、rope_theta 1M、与 Qwen3-14B 训练独立），
检验 P3968 定稿的跨模预测 P1-P4，并登记该模型的 γ_model 符号。

## 冻结要素

- 材料：NEUTRAL 32 句（3954 冻结逐字）；smoke=前 6 句。
- CE 口径：p3966.loss_forward_inj（sh 双列掩码）。
- 位置纪律：(pos==0)&vb；KO=HH 置零；左填充。
- 引擎：tests/glm5/kv_bf_qwen2_7b.py（自 kv_bf_qwen14 派生：Qwen2 类、无 q/k_norm、
  head_dim=hidden//heads）；启动前探针属性面（inter/head_dim 等 assert）。
- 种子 SEED=39691（旋转平面/随机方向/随机单元）。
- P3 注入 site=out[26]（倒数第二层，28 层架构的末期 MLP 对应位）。
- Lstar/top16：本模型 Part 1 扫描得出（能量序），main 内断言扫描可复现。

## 门（main 判）

- **G-P1 现象**：Lstar 处 top1 单元 pos0 HH ≥ 5×（其余单元中位数）。
- **G-P2a 剂量峰**：KO1..KO32 中存在 |d| ≥ 0.03 的峰臂（登记峰位置）。
- **G-P2b 随机干净**：|d(KO16RAND)| < 0.02 且 |d(R17_32)| < 0.05。
- **G-P3a 方向分离**：|d(OFF) − mean(rand3)| ≥ 0.3。
- **G-P3b 调谐开口**：mean(θ≤30°) < mean(θ≥60°)。
- **G-P4a Δ 单元**：|d(KO16+KOd16@26) − d(KO16)| ≥ 0.05 且 KOd16 > KORAND16（特异性）；
  极性（清偿/伤害方向）作登记不作门（第三模型 γ 先验未知）。
- **G-consistency**：P2 与 P3 两次独立测的 KO16 臂差 < 5e-4。

## 失败动作

任一门 FAIL 如实登记；若 P1 FAIL（无巨放电）→ 后续件改用 top 能量单元照常执行并标注
「现象缺位」，γ 登记仍然有效（这是合法结局：预测被证伪即科学结果）。
