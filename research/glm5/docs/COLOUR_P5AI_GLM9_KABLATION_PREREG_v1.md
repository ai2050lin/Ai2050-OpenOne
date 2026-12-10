# PREREG — COLOUR_P5AI_GLM9_KABLATION_v1 (Phase 3897)

## 目标命题（E2，可证伪）
P5z（3886）判 SUPPRESSION-DIFFUSE：清零比值最低 6 头（K=6）lift≈0。
硬伤登记：K=6 冻结较小；清零式消融可能被下游冗余吸收
（mean-replacement 未测）。本 phase 补齐：
1. 头级消融规模扩大 K ∈ {6, 16, 32}（比值最低 K 头，P5z 排名规则）；
2. 每个规模配 mean-replacement 对照（头输出切片替换为 NAT 全局
   均值，而非清零）——分离「移除有效信号」与「清零伪影」。
定「词类抑制头级分布化」的粒度上界。

## 材料 / 协议
- 材料：gen_material_v2() ∩ SINGLE_ASKS（n=198，P5z 同材料）；
  P5z 机器（per_head_ratios 排名 + 头输出切片干预 @ blocks 2/4/6/8）。
- 均值基准：NAT 前向时收集每块每头 z 切片的全 batch 全局均值
  (40, 32, 128)，替换臂使用该全局均值（非 per-packet）。
- 臂（8）：NAT；ZERO-K6 / ZERO-K16 / ZERO-K32；MEAN-K6 / MEAN-K16 /
  MEAN-K32；MEAN-RAND-K6（随机 6 头 mean-replacement 机器对照）。

## 冻结统计量与门
- lift(K, mode) = ratio_abl(L4) − ratio_nat(L4)；lift8 同理（报告）。
- G1 复现：r_nat4 与 P5z main 存档 nat_L4 差 ≤ 0.02；
  |lift(ZERO-K6) − P5z lift_abl| <= 0.05。
- G2 机器：|lift(MEAN-RAND-K6)| <= 0.05。
- G3 判决：
  - max(lift over ZERO-K16/32, MEAN-K16/32) < 0.10
    -> DIFFUSE-ROBUST（32 头粒度仍无头级承载；分布化上界=全体）。
  - 任一 ZERO-K >= 0.10 且对应 MEAN-K < 0.10
    -> SPARSE-GROUP-K{xx}（更大头组承载且非清零伪影）。
  - 任一 K：ZERO-K 与 MEAN-K 都 >= 0.10
    -> ARTIFACT-CONFOUND（效应来自「清零 vs 均值」差异而非移除
    抑制信号 -> P5z 判决须重审）。
  - 否则 -> KABLATION-MIXED。
- 行为 dflip 各臂如实报告（不进门）。

## 已知硬伤（预注册）
- 排名基于 NAT asked-ratio（per-head pooled），选头规则与 K 联动
  （K=16/32 含更多中排名头，非独立小集团检验）。
- 全局均值替换仍非完美对照（均值≠自然分布，二阶矩不同）。
- 单 seed；ratio 系 head-mean 口径（P5o.asked_ratio）。
