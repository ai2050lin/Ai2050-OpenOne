# P3970 (D9) 第四模型填表：gemma-3-4b-it 入门协议四件套 + 镜像罚-γ 相关检验 — 预注册 v1

[2026-12-11 18:05 取号 3970；冻结 sha 见 tests/gpt5/result/p3970_d9_fourth_model_freeze.txt]

## 目的

用 NEW_MODEL_ENTRY_PROTOCOL v1.1 四件套测第四个模型 **gemma-3-4b-it**（异族架构：
Gemma3 sandwich 层流——post_attention_layernorm 作用于注意力输出、MLP 由
pre/post_feedforward_layernorm 包夹；tied embeddings；q/k per-head RMSNorm 且
head_dim=256 使 Q/K 维 2048 ≠ 宽 2560；GQA 8/4；双层 rope——full θ=1e6 linear×8
vs sliding θ=1e4，full 层=5/11/17/23/29；MLP gelu_pytorch_tanh；262k 词表；
34 层；与 GLM4/Qwen3/Qwen2 训练独立），检验 P3968 跨模预测 P1-P4，登记该模型
γ_model，并补 P3969 未解问题的第四点：**镜像罚-γ 相关**（现有三点：GLM γ<0↔镜像
罚 1.794、Qwen3 γ>0↔0.747、Qwen2 γ≈0↔0.017——第四点落入该序则相关确立）。

## 冻结要素

- 材料：NEUTRAL 32 句（3954 冻结逐字）；smoke=前 6 句。
- CE 口径：3955 结构（sh 双列掩码、逐行 CE、token 加权池化）的 Gemma3 流实现
  （p3970.loss_forward_inj；共享 Qwen 流驱动器不适用于 sandwich 结构——D9 本地
  驱动器）。
- 位置纪律：(pos==0)&vb；KO=HH 置零；左填充；add_special_tokens=False。
- 引擎：tests/glm5/kv_bf_gemma3.py（自 kv_bf_qwen2_7b 派生：Gemma3 类、sandwich
  流、q/k_norm 先于 rope、双层 rope 按 layer_type、tied lm_head 重挂、head_dim=256）。
  **引擎正确性门 G_NATIVE**：smoke 先以原生 HF Gemma3ForConditionalGeneration
  （左填充批、显式 position_ids）存标准 logits（npz），引擎前向在同一批上复算，
  全列 max|Δ| < 0.05（smoke 与 main 两种模式均比对；native 与引擎分时驻留显存）。
- 种子 SEED=39701（旋转平面/随机方向/随机单元；+2 剂量随机、+3 随机单元）。
- P3 注入 site=out[32]（倒数第二层，34 层架构末期 MLP 对应位）。
- Lstar/top16/top32：Part 1 扫描（能量序）得出；KO32/R17_32 臂依赖 top32。

## 门（main 判）

- **G-P1 现象**：Lstar 处 top1 单元 pos0 HH ≥ 5×（其余单元中位数）。
- **G-P2a 剂量峰**：KO1..KO32 中存在 |d| ≥ 0.03 的峰臂（登记峰位置）。
- **G-P2b 随机干净**：|d(KO16RAND)| < 0.02 且 |d(R17_32)| < 0.05。
- **G-P3a 方向分离**：|d(OFF α=1) − mean(rand3)| ≥ 0.3。
- **G-P3b 调谐开口**：mean(θ≤30°) < mean(θ≥60°)。
- **G-P4a Δ 单元**：|d(KO16+KOd16@32) − d(KO16)| ≥ 0.05 且 KOd16 > KORAND16
  （特异性）；极性（清偿/伤害）作登记不作门。
- **G-consistency**：P2 与 P3 两次独立测的 KO16 臂差 < 5e-4。
- **G-native**（前置）：引擎 vs 原生 logits max|Δ| < 0.05，FAIL 则整轮作废。

## 登记（不作门）

- γ_Gemma3 = d(KO16) 符号与数值 → γ 谱第四点。
- 镜像罚 d(KO16+R180P0) → 与 γ 跨模四点对照表（3969 open item）。
- 角度调谐形态（near/far）、剂量 V 形（α∈{0.25,0.5,1,2}）、随机族 3 种子。

## 失败动作

任一门 FAIL 如实登记；若 P1 FAIL（无巨放电）→ 后续件改用 top 能量单元照常执行
并标注「现象缺位」，γ 登记仍然有效（合法结局）。镜像罚-γ 相关若第四点背离三点
线性序，如实登记为候选相关被证伪/需修正，不改门。
