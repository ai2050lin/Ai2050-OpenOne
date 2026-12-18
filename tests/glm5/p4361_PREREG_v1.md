# P4361 PREREG v1 — 自激回路因果化（强制生成 token 干预）

## 查重
P4359 为分组观察（生成 token 非随机分配）；强制 token 干预将同一 step0 态随机分配到不同延续 token——因果化的关键差异。无重复。

## 冻结输入
- `p4338_gen_rule2/states_gemma_step0.npz`（Hr，种子态）
- 类词/首字 id 集（P4357/P4359 冻结定义）
- P4359 组间跳升（+1.641/−0.814）作观察级对照值

## 干预设计（同一 step0 态 × 三臂强制 token）
- 臂 A（类词延续）：teacher-force 生成「水果」（类词整词）
- 臂 B（中性延续）：teacher-force「这」（指代词，生成态高频中性）
- 臂 C（问句延续）：teacher-force「吗」（qwen 自然路径的对照）
- 每臂=step0 态+强制 token 前向 → 新态 → 类词组 logit（相对口径）
- 读出同时记录自然路径 P4338 step1 态作锚（dev<1e-2 级一致性锚：自然 step1=自选 token 的特例）

## 假设与门
- H-CAUSAL：臂 A 类词 logit 显著高于臂 B/C（配对差 perm p<0.05，n=156 行配对）
- 门：A−B ≥ +0.5 nat 且 A−C ≥ +0.5 nat → **CAUSAL_SELF_EXCITATION**
- A≈B≈C（差<0.2）→ **STATE_NOT_TOKEN**（跳升来自 step0 态倾向非 token 内容——P4359 反转）
- 中间 → PARTIAL_CAUSAL
- 观察级对照：P4359 的 g1/g0 跳升差应与 A/B 差同号同量级（量级一致性报告，不作硬门）

## 严格审视预登记
1. 「水果」token 可能拆多 token——teacher-force 只加首 token；首 token≠整词的效应差异登记。
2. 臂 B/C token 选择冻结为「这」「吗」（单 token，常用）；若分词>1 token 改用首 token 并登记。
3. 强制 token 使前缀长度与自然路径一致（+1 token），位置效应可控。
4. step0 态的「前兆倾向」（P4359 审视 1）在此设计中被随机化消除（同一态三臂），这是本设计的核心优势。

## 预算
GPU <1 min（156 行 × 3 臂）。
