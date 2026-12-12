# P3986 / D23 预注册：18% 直传成分定案（NAT 背景 ZREST 对照 + L37 attention cut 联合）

- phase: 3986（memo_phase next 取号 2026-12-11 23:47）
- 域: NEUTRAL 全量 32 条；协议 = 3985 loss_freeze2（pos0 行多组钳制/置零）+ 3975 attn_cut（pos0 行 L37 attention 输出置零）
- 引擎: kv_bf_glm9 sha 85668be7527cf70d（断言）

## 背景
3985 归属：pos0 L38 MLP 输出域承载 ~82.3%（FGAIN_ZREST），剩 17.7% 为「直传/上游」。
但 3985 硬伤④：ZREST d=2.5871 混合「其余单元自然输出承重」（置零制造新伤）与「偏离伤害消除」，
FGAIN_ZREST d=0.3175 同样含承重成分——18% 直传估计被承重混杂污染，需对照分离。

## 臂清单（12 臂，KO16=top16g 模型级清单，mi=−off36@L36 pos0，AMP_LAYER=38）
锚定臂（历史逐位锚）：
1. NAT（无 KO 无注入）
2. KO16（模型级 L4 top16g 置零）
3. ZERO（KO16 + 0 注入）
4. MI@1（KO16 + mi 注入）
5. FGAIN（MI + GAIN3 钳回 NAT hh）——锚 rate 0.6948
6. ZREST（MI + 其余 13693 置零）——锚 d 2.5871
7. FGAIN_ZREST（MI + GAIN3 钳回 + 其余置零）——锚 d 0.3175

新臂（本 phase 判决）：
8. ZREST_NAT：NAT 背景（无 KO 无注入）+ 其余 13693 置零 → 承重损伤 c_load
9. CUT37_NAT：NAT 背景 + attn_cut=[37]（pos0 行 L37 attention 输出置零）→ attention 承重基线
10. CUT37_MI：KO16+MI + attn_cut=[37] → L37 attention 通道消罚
11. CUT3738_MI：KO16+MI + attn_cut=[37,38] → L37+L38 attention 联合
12. CUT37_FGAIN：KO16+MI + attn_cut=[37] + GAIN3 钳回 → 双通道联合封口

## 判决门（main 前冻结，门写比例不写绝对数）
- G-A 锚定：KO16 d=−0.1078±0.02；MI@1 d=1.7942±0.15；|ZERO−KO16|≤0.02；
  rate_FGAIN=0.6948±0.03；|d_ZREST−2.5871|≤0.05；|d_FGZ−0.3175|≤0.02。
- G-D1 承重分离（主判决）：rate_direct = (d_FGAIN_ZREST − c_load)/mir，mir=d_MI@1。
  rate_direct ≥ 0.10 → 直传通道实存（延续 3985 G-Z1 语义）；
  rate_direct < 0.10 → 18% 直传改判为 ZREST 承重混杂（attribution 修正）。
  同时报告 c_load 与校正后 ZREST 净偏离伤害（d_ZREST − c_load）。
- G-D2 attention 通道：rate_CUT37_MI − rate_FGAIN ≥ 0.05 → L37 attention 直传贡献 ≥5% 实存。
- G-D3 联合封口：rate_CUT37_FGAIN ≥ 0.90 → MLP+attention 双通道封闭（机制图完备）。

## 预期与解释框架
- 预期 c_load > 0.3（3985 ZREST 语义混杂实存）；rate_direct 落 0.05–0.15。
- CUT37 若无效（rate 差 <0.05）→ 直传不经 pos0 自注意力分支，指向残差恒等项/L39+ 读出。
- CUT3738−CUT37 差值 = L38 attention 增量贡献。
- 联合封口若 ≥0.90：镜像罚机制图闭环（L4 KO→L36 注入→L37 attention/MLP→L38 GAIN3 输出偏离
  69.5% + OPEN5 补偿 + attention 直传 + 残差恒等）；若 <0.90 → 存在第三通道，P3987 立案。

## 纪律
smoke(NEUTRAL[:6]) → 臂清单核对 → freeze 多哈希当场复制 → main 后台 → 判决 → MEMO append。
