# P4359 PREREG v1 — gemma 类词 step1 提升来源分解

## 查重
P4357 观察到类词 step1 跳升并登记「来源分解」为开放问题 1；本相位为其闭环。无重复。

## 冻结输入
- `p4338_gen_rule2/states_gemma_step{0,1}.npz`（Hr）
- `p4338_gen_rule2/raw_gemma.npz` cont_hist (156,4)——步 1-4 生成 token id
- P4357 三组 token id 定义（cls/first/freq，冻结引用）

## 假设
- H-SELF：跳升集中在「step1 生成 token 是类词/首字」的行——生成类词→状态强化类词延续=自激回路（列举循环闭环机制）
- H-PREFIX：跳升与生成 token 无关（任何延续 token 的前缀效应）

## 指标与门
- 分组 g1=cont_hist[:,0]∈cls∪first token 集；g0=其余
- 组内类词组 logit 跳升（step1−step0，相对口径 −全词表中位）
- 门：g1 跳升 ≥2×g0 跳升且 g1 >0.5 nat → **SELF_EXCITATION_LOOP**
- g1≈g0（比值<1.5）→ **PREFIX_GENERIC**；中间 → PARTIAL
- 复现锚：全体行跳升中位 ≈P4357 cls 组 +0.63（dev<0.15，组定义略异）

## 严格审视预登记
1. 分组非随机（生成 token 由 step0 态决定）——组间基线（step0 类词 logit）差异用组内 step0 配对差规避。
2. g0 行的生成 token 仍可能语义相关（如「这」）；g1 集合定义冻结为 cls∪first 4+4=8 id。
3. 单步（step1）口径；step2-4 平台期不检验。

## 预算
GPU <1 min（312 行全词表一次前向）。
