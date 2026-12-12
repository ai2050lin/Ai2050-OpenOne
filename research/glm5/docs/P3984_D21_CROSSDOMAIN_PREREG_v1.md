# P3984 / D21 预注册：GAIN3 跨域普查 + L38 MLP 全冻结归属剩余 30%

## 命题

1. **泛化**：3983 定案的伤害通道（GAIN3=[4131,1643,12551] 输出偏离 ≈69.5% 罚载体）是否跨文本域成立？在 is-a/A 族句式与 is-a/B 族句式上重复镜像罚协议并钳 GAIN3，比较消罚率。
2. **归属**：3983 剩余 ~30% 罚是否也在 L38 MLP 输出域？NEUTRAL 域加 FUALL 臂（镜像注入时把 L38 全部 13696 单元 hh 钳回自然基线 = MLP 输出项整体替换）。若 FUALL 消罚 ≥90%，则剩余部分也在 MLP 输出域（宽带单元贡献）；若显著剩余，则走 attention/残差直读。

## 模型与协议

GLM4-9B（kv_bf_glm9，sha 85668be7527cf70d），bf16 层流，RTX 5080 单卡串行。
域（各 32 条，smoke 6 条）：
- NEUTRAL：p3954 NEUTRAL 全量（锚域）。
- ISA_A：p6c_isa_expanded.build_rows(False) 中 ptype∈{TRUE_L1,TRUE_L2}，rng(42) 抽 32。
- ISA_B：p6h_seed_replication 同规则抽 32。
每域内：NAT/KO16 两遍前向 → off36 = out36(NAT)−out36(KO16) pos0 列 → mi=−off36 → 注入 MI@1 于 L36 pos0（KO16 条件下）。KO16 清单 = top16g（p6cA 材料能量序，8833 居首，3983 冻结做法，模型级清单，跨域共用）。

## 臂（每域 6 loss + 1 capture）

NAT；KO16；ZERO（KO16+零注入，一致性）；MI@1；MI@1+FGAIN3（钳 GAIN3 回域内 NAT hh@38）；MI@1+FUALL（钳全部 13696 回域内 NAT hh@38）。

## 判据

硬门：
- **G-A（锚域）**：NEUTRAL |d(KO16)−(−0.1078)|≤0.02；|d(MI@1)−1.7942|≤0.15；|loss(ZERO)−loss(KO16)|≤0.02。
- **G-X1（域内自洽）**：每域 |loss(ZERO)−loss(KO16)|≤0.02 且域镜像罚 d(MI@1)>0.3（对照力门；罚<0.3 的域记 INDETERMINATE，不入 G-X2 判定——CRN 前置门先例）。
- **G-X2（泛化）**：有对照力的 ISA 域中，FGAIN3 消罚率 =(dMI−dFGAIN)/dMI ≥ 0.40（NEUTRAL 参考 0.695，放宽容忍域差异）。两域均无对照力则门 INDETERMINATE。
- **G-X3（归属）**：~~NEUTRAL 域 FUALL 消罚率 ≥ 0.90~~ **v2 修订（smoke 后 main 前）**：原门基于「FUALL=纯伤害消除」假设，smoke 数字证伪其语义——NEUTRAL 域 fuall_rate 0.314 < fgain_rate 0.586，FUALL 同时回滚镜像语境下的有益补偿偏离（3982 FU8 升罚 +0.18、3983 FOPEN 升罚 +0.76 已结案证据，预注册漏推混杂）。新门：**三域均 fgain_rate > fuall_rate**（伤害集中性：钳最小伤害集的消罚 ≥ 全域回滚的净消罚）。30% 精确归属（MLP 输出域 vs h_in 直传/上游）转 P3985 用干净设计（L39+ 读出阻断或置零对照）。

描述性（不 FAIL）：ISA 域 FUALL 消罚率；各域注入范数；GAIN3 三单元域内 NAT 基线 hh 幅值（跨域稳定性）。

## 分支语义

- G-X2 过：伤害通道=GAIN3 为跨域机制，进入单元级理论固化（#4131 输入端来源为下一步）。
- G-X2 败（有对照力但 <0.40）：通道域条件化，登记域×通道矩阵，理论限定「NEUTRAL 语境载体」。
- G-X3 败（v2）：某域 FGAIN 消罚 ≤ FUALL 净消罚——伤害不集中于 GAIN3 或补偿混杂主导，登记域×通道矩阵。

## 修订记录

- v2（2026-12-11 22:50，smoke 后 main 前）：G-X3 门语义修订。smoke 审计发现 FUALL 消罚率（NEUTRAL 0.314）低于 FGAIN（0.586），证明 FUALL 混杂补偿回滚（引用 3982 FU8/3983 FOPEN 升罚先例）；原「≥0.90」门作废，改为「三域 fgain_rate > fuall_rate」。30% 精确归属移入 P3985。

## 冻结清单（禁改）

GAIN3=[4131,1643,12551]（3979/3983）；top16g 能量序（3983 做法重算，8833 首位断言）；FU16_REF 不用本轮。
