# P6U_HEAD_KO_PREREG_v1

Phase 3930 — P6u L32 特化五 head（13/4/8/26/5）knockout 头级因果确认。

## 背景
- P6k（3918）：L32-36 答案位对空位 span attention mass=事实位基线 34-44×；P6s（3928）：L32 read 载体=特化五 head {13,4,8,26,5}（STD/BLANK 同集、INV 恰关此组）；P6n（3921）：span 表示重置全惰性 → read 伴随性。
- 预测：五 head 零化无害（伴随性头级确认）；若有害→翻案 P6n（read 功能性）。

## 设计
- 材料：p6k.build_rows(False) 320 行（STD/BLANK/INV/BOX/SOMEONE ×64），WHO 封闭集 argmax。
- 干预：block 输出 o_proj 前 z（nn,width,32,128）零化指定 head——
  - KO32-5HEAD：{32:{13,4,8,26,5}}
  - KO32-RAND5 ×3 seed（39301/39302/39303）：其余 27 head 中随机 5 个（程序对照）
  - KO36-TOP5：{36:{28,30,18,19,24}}（L36 分布组对照）
  - NAT 无干预。
- 操作检查：每 KO 臂 mean|Δlogit|(last pos, 全词表) 相对 NAT>0.01（否则 MACHINERY-DEAD）。

## 判决门（先固定后跑）
- drop(arm)=NAT acc−KO acc（每臂）；主判据用 max_arm_drop：
  - **CONFIRM-ACCOMPANIED**：KO32-5HEAD max drop ≤0.02 且 RAND5 max drop ≤0.05 → P6n 伴随性头级确认（read 非功能路径定案）。
  - **OVERTURN-P6N**：KO32-5HEAD max drop ≥0.05 且 <RAND5 drop → read 功能性，翻案。
  - **CONFOUNDED-NONSPECIFIC**：RAND5 max drop ≥0.05 → 零化程序本身破坏性，5HEAD 结果不可解释（如实报告）。
  - **GRAY**：其余（0.02-0.05 灰区，报告全表）。
- 次级：KO36-TOP5 drop（预测 ≤0.02）。

## 纪律
- 零化在 o_proj 之前（残差注入=0，非 mean-replace）；NAT/KO 同批材料同序；rand seed 固定；门跑前固定。
