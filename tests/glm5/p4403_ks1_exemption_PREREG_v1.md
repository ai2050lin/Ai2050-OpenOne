# P4403 PREREG v1 — ks1 豁免定量规则（零 GPU）

## 目标

P4398 G-KS-STRAT（ks1 逃逸率 0.0）的机制化：豁免是否可由「基线余量+压制
净额」的加法规则定量解释，或需要交互项专属保护。数据=P4387 qwen raw
（g8 step1-2 logits）+P4342 base，dc=kd[wrong]，dc2 行（n=78）行级分析。

## 定义

- 逃逸标签 esc：dc2 行 sumM_g8_am==0（step1 47/78=0.6026）
- 加法反事实：cf = base+Dp+Dd；二分类预测 pred_esc = (cf.argmax==0)
- 全加法复合预测器（幸存类 1 规则）：comp = (base1−base0)+(Dd1−Dd0)+(Dp1−Dp0)
- 纯 mep：mep = base1 − max(base0, base2)（P4390/P4394 口径）
- 交互项：e = Δsum − Δp − Δd（P4398 口径）

## 标定（勘察值，round4；v1.1 勘误：复合器统一 fullnet 口径）

- cf 二分类效度（acc vs esc）：step1 **0.8974**；argmax 完全匹配 0.7949
- Spearman(mep,esc) = **−0.6552**；Spearman(comp_fullnet,esc) = **−0.8279**
  （Δρ=−0.1727；v1.0 标定段 −0.8384 为 delta-net 复合器口径，两口径
  Spearman 均满足 G-RANK-INCR 门，v1.1 统一 fullnet 以与 G-KS1-INTERACT
  的 comp 同口径；delta-net 值 −0.8384 移入 S 表）
- ks1 dc2 行（n=26）：comp>0（加法预测幸存）份额仅 **0.3462**（实际 ks1 行
  100% 幸存）→ 加法规则对 ks1 层失效；e_1>0 份额 **1.0000**、e_1−e_0>0
  份额 **0.9615**、e med [5.73, 9.31, 0.45]（step1）/ [4.56, 9.28, −4.39]
  （step2）——交互抬升专注幸存端点类 1

## 锚（v1.1 勘误）

- A3 锚值改为 comp_fullnet Spearman = −0.8279（容差 5e-4）；A2 acc=0.8974
  维持。

## 主门

- **G-RULE-EFFICACY**：cf 二分类行级效度 ≥0.85（step1，标定 0.8974）
  → 加法近似规则对落点整体可用（描述性）
- **G-RANK-INCR**：Spearman(comp,esc) − Spearman(mep,esc) ≤ −0.10
  （标定 −0.8384−(−0.6552)=−0.1832）→ margin−net 复合排序效度显著增量
- **G-KS1-INTERACT**：ks1 dc2 行 e_1>0 份额 ≥0.9（标定 1.0）且 comp>0
  份额 ≤0.5（标定 0.3462）→ ks1 豁免=**交互项专属保护**，非基线余量单独
  可解释（加法规则在豁免层失效）

## 判决

- 三门全过 → **EXEMPTION_INTERACTION_PROTECT**（豁免双层结构：一般行=
  加法 margin−net 规则描述性可用；ks1 层=交互项专属保护）
- G-RULE-EFFICACY 败 → RULE_FAIL_DESCR_ONLY
- G-KS1-INTERACT 败 → EXEMPTION_ADDITIVE（豁免可被加法规则解释）

## Support 表（registered，无门）

- S1 argmax 完全匹配 step1 0.7949 / step2 0.5128（跨步衰减）
- S2 ks1 行 e med 谱（两步）
- S3 step2 cf 效度衰减（0.8974→? 登记实测值）

## 禁止事项

- 规则为描述性近似：禁机制引用（「落点由加法决定」禁止；P4398 G-ADD-FAIL
  已证交互补偿存在，两结果兼容——e>0 补偿存在且 argmax 大体不变）
- 禁真实阈值主张；S 表禁升级主结论
