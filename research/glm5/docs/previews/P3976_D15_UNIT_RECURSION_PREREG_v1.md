# P3976 (D15) 预注册 v1：L38 MLP 敏感单元定位与跨模对照

时间：2026-12-11 20:35 ｜ 模型：GLM4-9B（主）+ gemma-3-4b-it 带内（对照）｜ 协议：NEUTRAL 32 句（smoke 6 句）

## 背景

P3975 ALL-PASS 定案：GLM 镜像罚 = pos0 残差 −off 分量经 **L38 MLP** 单点非线性放大（8.6×，Δmlp@38=4059.6）→ pos0 列直读 logits。遗留：L38 MLP **内部哪些单元/方向**承载放大；γ≥0 模型（gemma 带内镜像≈随机/有益）是否缺该放大器。

## 假设

- H1（单元级载体）：L38 MLP 的 −off 敏感单元（score=|Δact|×||down[:,u]||，Δact=MI@36+KO vs KO 的 pos0 MLP 中间激活差）KO 后镜像罚显著消除。
- H2（跨模缺位）：gemma 带内在 SITE=32 注入 MI 后，SITE+1（L33）MLP 的残差域放大率（Δout/Δin）显著低于 GLM L38（8.6×）。

## 臂

### GLM（loss_forward_inj2，锚 ko_layer=4, ko_idx=top16g）
1. NAT / KO16 / MI@36（锚复现：KO16 −0.1078±0.02、MI@36 +1.7942±0.05）
2. 敏感单元定位：capture_hh_inj @38 ×（KO、KO+MI@36）→ unit_scores → top16u/top4u；rand16（SEED+1）
3. MI@36+KOu16@38、MI@36+KOu4@38、MI@36+KORAND16@38
4. KOu16@38 alone（安全对照：断连代价须 << pain）

### gemma 带内（g_loss_inj2，锚 ko_layer=11, ko_idx=GEMMA_TOP16）
5. NAT / KO16 / MI@32（锚：KO16 −0.6799±0.05、MI@32 −0.7481±0.08）
6. 敏感单元定位：gemma 流 capture @33（KO、KO+MI@32）→ score=|Δact|×||down33[:,u]|| → top16u；rand16
7. MI@32+KOu16@33、MI@32+KORAND16@33

KO 单元语义：MLP 中间激活整句列置零（沿 3966/3974 ko_layer2 语义）。

## 门

- **G-A**（锚）：四处锚均在容差内。
- **G-U1**（核心）：elim_u16 = (pain − residual(MI+KOu16@38)) / pain ≥ 0.5 且 elim_rand < 0.25；pain = d(MI@36) − d(KO16)，residual = d(MI+KOx) − d(KO16)。安全对照：|d(KOu16 alone)| ≤ 0.3×pain。
- **G-U2**（剂量）：elim_u16 ≥ elim_u4 − 0.05。
- **G-X1**（跨模放大率）：残差域 amp = mean||down(hh_MI)−down(hh_KO)|| / mean||pp_MI−pp_KO||（pos0/pos1 行）；要求 amp_gemma@33 < 2 且 amp_glm@38 ≥ 6。

## 判决语义

- G-U1 FAIL = 定案信息：载体仍为「响应模式」层级（单元存在性不承载），与 3966/3974 三次复刻一致 → L38 内部按方向/子空间分解立项。
- G-X1 PASS = γ 特异性的机制定位（放大器为 GLM 族特有）；FAIL = 放大器通用而极性/下游读出差异。

## 失败动作

锚失败→停止判决；engine sha 断言失败→停止。selftest：合成数据上 capture/score/loss 臂端到端（CPU 不覆盖 GPU 路径，GPU smoke 全臂出数审计）。

## 冻结

script + kv_bf_glm9 + kv_bf_gemma3 + prereg 四哈希；锚常量从 3974/3972 report.json 读取并在 main 中断言。
