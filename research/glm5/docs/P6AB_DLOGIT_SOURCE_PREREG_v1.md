# P6AB_DLOGIT_SOURCE_PREREG_v1

Phase 3937 — P6ab：P6u dlogit 0.222 的内容来源（read 五 head KO 的 logit 变化 token 家族分解）。

## 背景
- P6u（3930）：L32 read 五 head {13,4,8,26,5} KO 全臂 acc drop=0（答案路径因果惰性），但 dlogit=mean|Δlogits|=0.222 ≫ RAND5 0.05-0.07——KO 确实移动了 logit 向量，只是不改变候选间 argmax。
- 未决：0.222 的质量落在**哪些 token** 上——答案词（subj）、动作/地点词、fewshot 内容词、模板/功能词，还是弥散全词表？

## 设计（P6k 材料 320 行，复用 p6u.forward_ko）
- **臂**：NAT、KO32-5HEAD（{13,4,8,26,5}）、KO32-R39301/39302/39303（与 P6u 同 seed 可比）。末位 logits (n,V)。
- **token 家族**（按 vocab id 集合，冲突按优先级 ANS>ACT>PLACE>FEW_ENT>TPL>REST 归属）：
  - ANS=4 subj 词 id；ACT=4 动作词 id；PLACE=4 地点词 id；
  - FEW_ENT=fewshot 内容词 {爷爷,奶奶,教室,菜园,下棋,浇花} 的 id；
  - TPL=模板/功能字 {在,？,。,答,：,谁,什么,哪里,是否,是,否} 的 id；REST=其余 vocab。
- **指标**：①各家族 mean|Δlogit|（KO−NAT，全行）；②真实答案 token 的带符号 Δ（行级 mean）；③候选 margin（true subj − max 其它 subj）NAT vs KO 变化；④全词表 top-30 mean|Δ| token 及解码串。
- **判决**（门跑前固定：0.3、2×、0.1）：
  - V1 家族支配（KO32-5HEAD）：f_ans≥2×f_rest 且 f_ans≥0.3 → **ANSWER-TOKEN-DOMINANT**；(f_few+f_tpl)≥2×f_rest 且 ≥0.3 → **CONTEXT-TOKEN-DOMINANT**；任一 ≥2×f_rest → **MIXED-TARGET**；否则 **DIFFUSE-DELTA**。
  - V2 五 head 特异性（vs RAND 均值）：spec_ans=f_ans(5head)−mean f_ans(rand)≥0.1 → **ANSWER-SPECIFIC**；否则最大家族 spec≥0.1 → **FAMILY-SPECIFIC:<fam>**；否则 **NONSPECIFIC-PROFILE**。
  - V3 带符号方向（真实答案 token）：mean Δ≤−0.1 → SUPPRESS；≥+0.1 → BOOST；否则 NEUTRAL。
- 预测：acc drop=0 + margin 可能收窄 → 预期 Δ 集中在 ANS 家族（答案 logits 被压但序不变）或 TPL 家族（句式层），REST 弥散底噪。

## 纪律
- 全局固定 pad（forward_ko 已按全 prompt 列表 max width）；subj 单 token 断言沿用；家族 id 集合互斥断言进 selftest；门 0.3/2×/0.1、seed 39301-39303 跑前固定；GPU 后台+stdout 落 .txt；判决绑定家族口径注记。
