# P4357 PREREG v1 — gemma 列举循环机理

## 查重
P4338 记录了 gemma 生成 top1 分布（regime）但未解释其来源；类词/首字/频率对照的 logit 轨迹分解无先例。无重复。

## 冻结输入
- `p4338_gen_rule2/states_gemma_step{0..4}.npz`（Hr 态，156 行）
- `allowed_gemma.npy`（白名单 25276，仅作上下文）
- P4338 regime（top1 分布）作复现锚：step3 top1 首位=水果 44/156

## 假设（三候选）
- H1 CLASS_SPECIFIC_BOOST：类词 token（水果/动物/家电/衣物）logit 水平随生成步特异性上升
- H2 FREQUENCY_PRIOR：所有高频名词同步上升（生成态整体向高频词漂移）
- H3 PART_TOKEN_DECOMP：上升集中在类词首字（电/家/水/果/动/物/衣/蔬），整词由首字延续拼出

## 指标
三组 token 的 logit 中位轨迹（step0-4，全词表读出）：类词整词组、类词首字组（类词首 token）、频率对照组（东西/说法/问题/情况/方法/结果——与类词同为通用名词，P4336 已观测它们在 qwen S6 top1 出现）。
- 复现锚：step3 全词表 argmax∈类词集比例 ≈ P4354 的 0.5321（dev<0.02）

## 判决树
- 类词组 step4−step0 增量 > 频率对照组增量 ×2 → **CLASS_SPECIFIC_BOOST**
- 两组增量差 <2× 且都显著上升（>2 nat）→ **FREQUENCY_PRIOR**
- 首字组增量 > 整词组 ×2 → **PART_TOKEN_DECOMP**
- 混合按最大比值归属；全组增量 <1 nat → **NO_BOOST**（与 P4354 矛盾，需停）

## 严格审视预登记
1. logit 水平受 softmax 分母漂移影响——用 logit−全词表中位的相对水平，绝对/相对双报。
2. 频率对照组频率未必精确匹配类词——增量为组内中位差，跨组比较为比值判据（容差预注册）。
3. step0 类词 logit 本身可能极高（种子态类词在句尾）——增量基线从 step0 起算会低估；平行报告 step1−step0。

## 预算
GPU <3 min（156×5 步全词表一次前向）。
