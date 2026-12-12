# COLOUR_P5B_GLM9_NEURO_PATCH_PREREG_v1

Phase 3860 ｜ E2（干预）｜ GPU ｜ 依赖：P5a（3859）nn_capture.npz、P3m（3855）干预机器、P3l/P3m 材料

## 0. 动机（Phase 3857 三联之②）

P3m 已证明承载窗 L30+（子空间 patch flip 0→0.55→1.0，L38 剂量单调 3.9×），
但子空间是 10 维残差流坐标——**参数级载体未知**。本轮直接对撞「分布式编码预言」：
把 P5a 普查出的 top-K 色神经元激活逐值替换为反事实源的值（参数级 patch），
与同块 10 维子空间 patch 同台比较。若小 K 神经元级干预即翻转行为，
即打开参数级承载通道（局部化）；若只有大 K 才翻转，分布式成分主导。

## 1. 对象与选择规则（冻结）

- 材料：P3m gen_rows() 原样复用（66 orig color-ask + 198 反事实源，K_PRIMES=(1,4,7)，
  P3m NOUNS 10 词集）。评分与 base/对照机器与 P3m 逐位同构（delta_flip 于色词元
  logits，flip=argmax==cj）。
- 神经元选择：P5a nn_capture.npz 按块 b 用 P3i 材料 264 行 pooled eta²_color
  top-K（K∈{64,128,256,512}），冻结规则、与干预材料独立（防选择-检验循环）。
  迁移检查（不设门，如实报告）：roster 神经元在 P3m orig 基线 hh 上的 color eta²。
- 窗：{20, 24, 30, 36, 38}（P3m 同）。
- patch 语义：块 b 的 MLP 中间态 hh（last position）逐值替换：
  hh[idx_top] ← hh_src[idx_top]（值替换，非加性）。

## 2. 臂（每窗）

- neuro@256：top-256 色神经元 ← 正确源值。
- rand@256：同 K 随机神经元 ← 同源值（内容对、坐标乱）。
- mism@256：top-256 神经元 ← 错配源值（源行置换，P3m mism 同构；坐标对、内容错）。
- subspace@1.0：P3m 协议 10 维 V、alpha=1.0（一致性锚，复现 P3m L20 绝缘/L30+ 承载）。

## 3. 门与判决（冻结分支）

- Stage 1（每窗，neuro）：adj = (med_neuro − med_rand)/sd_rand ≥ 3 且
  flip_neuro > flip_mism（P3m scan_gate 同形同值）。
- Stage 2：过门窗取 adj 最佳窗做 K 剂量 {64,128,256,512}；单调
  （dose_monotone，P3m 同式）。
- NEURO-CARRIER-LOCALIZED：任一窗过 Stage 1 且剂量单调且 flip@K=128 ≥ 0.5
  → 中小 K 即翻转，参数级承载局部化。
- NEURO-CARRIER-DIFFUSE：过 Stage 1 且剂量单调但 flip@K=128 < 0.5
  → 只有大 K 翻转，分布式承载。
- NEURO-INSULATED：无一窗过 Stage 1 → 神经元坐标同样绝缘（存储带判据延伸）。
- SUBSPACE-DOMINANT：neuro 全不过而 subspace 过 → 子空间有效而单神经元无效
  （分布式直接证据）。
- 其余 → MIXED（D16）。

## 4. 工程纪律

- selftest：①hh 值替换机器（合成张量逐值核对，含 last-position 掩码）；
  ②p3m delta_flip/flip_rate/dose_monotone/scan_gate 回归（冻结值）；
  ③选择规则（合成 eta²→top-K 有序、无负步幅、种子可复现）；
  ④判决分支全覆盖；⑤材料 gen_rows 66/198 断言。
- GPU 一次一模型；预计 ~55 分钟（<3h 直接运行）；进度逐包打印。
- 每段独立查退出码；freeze 后改动重走四段。
