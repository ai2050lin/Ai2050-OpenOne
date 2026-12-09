# COLOUR_P2D_PYTHIA_CHAINPEAK_PREREG_v1

Phase 3821 | CPU | 单模型 pythia-160m | 材料=P2b 模块逐位复用（R-MET-55）

## 问题
P2b 发现 chain2 在 step25000/65000 双峰 0.5312，最终（main）仅 0.0938。P2c 已证谷点 KV 通路完好（teach_effect 全正），失败=发射位格式 token 竞争。本实验判别：**链峰后的能力丢失是发射态问题还是检索层退化**。

## 设计
7 checkpoint：main / step25000(峰) / step32000 / step65000(峰) / step96000(谷) / step101000(谷) / step106000(峰)。32 对伪词（P2b 逐位一致）。

每 ckpt 对 chain2 每个 case 测两层：

1. **中间检索探针（probe 位）**：截断 prompt 至 `The C has the same color as the `（rel2 行末），下一 token 分布中 taught 色的**色内排名**（rank_probe）与 top-1 是否色词。此位是链的真正中间解引用读取位（P2c 副报 rebind 写穿同族）。注意 probe 位答案=taught（C 经 B 解引用 A 的色），与完整链答案一致。
2. **答案位发射剖面**：完整 chain2 prompt 最后位置：margin(taught)、rank_ans（色内排名）、top-1 token 字符串、greedy-4 步 pred。

chain1 同剖面作单跳对照。

## 失败分解（chain2 且 pred≠taught）
- 检索失败：rank_probe > 1（中间解引用未把 taught 送至读取位）
- 发射失败：rank_probe == 1 且 rank_ans == 1 但 top-1 非色词（格式 token 竞争，P2c 机制）
- 发射-选择失败：rank_probe == 1 且 rank_ans > 1（检索到了但答案位色间竞争错位）

## 判据（主判，形状化）
- **CHAIN-PEAK-EMISSION-LIMITED**：峰点（25k/65k）probe 位 rank==1 比例 ≥0.9 且发射失败占峰点失败 ≥2/3 → 峰期检索完好、丢失在发射层（可塑性=发射先验漂移）
- **CHAIN-PEAK-RETRIEVAL-REAL**：峰点 probe 位 rank==1 比例显著高于 main（≥+0.15 绝对）且 main 检索失败占主导 → 链检索真退化
- **MIXED-DECOMPOSITION**：两者皆不达

门序：main 锚 chain2 acc 逐位=P2b（0.0938）且 chain1=0.2188；base 不测（P2b 已证地板恒定）。

## 副报
top-1 token 分布（谷 vs 峰 vs main）；probe 位与答案位 margin 相关；chain1 对照剖面。

## 硬伤预案
probe 位假设「rel2 行末是解引用位」来自 C18 rebind 写穿证据（GLM L30-39），pythia 结构不同则 probe 位可能无信号——若 probe 位 rank==1 比例全程 ≤0.5 且与 acc 无相关（corr<0.3），记 PROBE-INVALID，退回仅答案位剖面描述性判决（D7 两级）。

## 止损
单轮即判，无家族延续（P2 家族预算另计：P2a/b/c/d 为同预注册族第 4 轮，若四轮皆 NULL 性质判据则 P2 行为线收束转几何重设计）。
