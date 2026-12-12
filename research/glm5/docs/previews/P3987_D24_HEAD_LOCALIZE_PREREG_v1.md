# P3987 / D24 预注册：L37 attention 补偿 head 定位

- phase: 3987（memo_phase next 取号）
- 背景：3986 发现 pos0 L37-38 attention 在镜像语境补偿性承重（cut37 升罚 0.4017=2.1959−1.7942）。
  本 phase 定位承载 head（32 query heads，GQA 32/2，head_dim 128）。
- 协议：3985/3986 CE 协议 + p6u pre-o_proj per-head 置零（仅 pos0 行，L37）。
  head 切片 = z[p0r, p0c, h*128:(h+1)*128]。

## 臂清单
阶段一（镜像语境，KO16+MI@1）：
1-4. NAT / KO16 / ZERO / MI@1（锚）
5. CUT37_MI（复现锚 d=2.1959±0.02）
6-37. HEAD{0..31}_MI：逐 head 置零（KO16+MI@1）
阶段二（NAT 背景，仅阶段一 top5 补偿 head）：
38-42. HEAD{top5}_NAT：NAT 背景（无 KO 无注入）逐 head 置零

## 度量
- head 效应 effect_h = d(HEAD_h_MI) − d(MI@1)；effect_h>0 = 补偿承重（切断升罚），
  effect_h<0 = 伤害 head（切断消罚）。总补偿承重 = Σmax(effect_h,0)，对照 cut37 总效应 0.4017。
- NAT 效应 nat_h = d(HEAD_h_NAT) − 0。

## 判决门（main 前冻结）
- G-A 锚定：KO16 −0.1078±0.02；MI@1 1.7942±0.15；|ZERO−KO16|≤0.02；|d_CUT37_MI−2.1959|≤0.02。
- G-H1 集中性：max_h effect_h ≥ 0.10（≈cut37 总效应的 25%）→ 补偿承重集中于少数 head。
- G-H2 镜像特异性：top5 head 的 Σnat_h ≤ 0.3 × Σeffect_h（top5）→ 补偿为镜像特异而非一般承重。

## 预期
- 分布偏斜（少数 head 承载大部分补偿）；存在少量伤害 head（effect<0）为描述性报告。
- 若 G-H1 败（分布平坦）→ 补偿弥散于 attention 全体，head 级机制图改记「分布式补偿」。

## 纪律
smoke(NEUTRAL[:6]) 全臂结构 → 臂清单核对 → freeze 多哈希 → main → 判决 → MEMO → log。
