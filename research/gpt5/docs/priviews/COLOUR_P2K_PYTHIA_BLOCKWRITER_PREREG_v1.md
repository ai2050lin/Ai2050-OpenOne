# COLOUR_P2K_PYTHIA_BLOCKWRITER_PREREG_v1（Phase 3830，'\n'-上游写入家族 D12 第 1/3 轮）

**日期**：2026-12-08 17:20（CPU 轨道）
**问题**（理论综合未解第 1 条，P2j 后续）：'\n'−色 gap 振荡的机械上游在哪个 block？P2j 证明 final LN gain 通道是分布式时变加权（非维级局域）——振荡内容（x̂ 方向）由上游 block 写入残差流。定位写入层：**每层输出经 final ln 后的 lens gap 增量与 gap_full 的跨 ckpt 同步**。

## 用词约束（E1 剖面）
「写入」限定为「该层投影增量与振荡序列同步（|ρ|≥阈）」，剖面归因；**已有逐层读出≠完整因果路径**（MEMO 方法表原话），禁称因果必然。语料去重重启混淆并列（P2b 硬伤）。

## 设计（冻结）
- **材料**：chain1 32 案例（P2b/P2i/P2j 同源同序）；全 155 ckpt × 单步 forward；hook 抓 12 层 block 输出（裸 Tensor，R-MET 已知）+ gpt_neox.emb 输出（x_0）。中间层 lens 无校准声明：raw logit lens 仅剖面。
- **主口径（final-ln lens，恒等式闭合）**：per-case 固定 dW = W_U['\n'] − W_U[best_c]（最终层 best_c，全层共用）；gap_lnl_l = (ln(x_l)@dW)，ln 固定用实测 final γ/β（x̂ 逐层各自 μ/σ）。gap_lnl_12 经 dW 双向差 == gap_full？——精确恒等式：gap_full − (ln(x_12)@W_U)['\n'] + (ln(x_12)@W_U)[best_c] == 0（同一 ln 同一 W_U）。**门**：逐案 |gap_lnl_12(双向差) − gap_full| < 0.05（全 155×32）。
- **增量定位（主终点）**：Δgapln_l = gap_lnl_l − gap_lnl_{l−1}（l=1..12，l−1=0 用 x_0 经 ln）；跨案均值 → 序列 Δ[k,l]（155×12）；ρ_l = spearman(Δ[:,l], gap_series)（gap_series=per-ckpt mean gap_full）。
- **副报（无门）**：①raw logit lens 剖面：gap_lens_l=(x_l@W_U)[nl]−max_c(...)，竞争出现层与符号翻转层；②写入层 attn/mlp 分解：hook attention/mlp 子模块输出，raw 增量 ΔA_l@dW、ΔM_l@dW（线性精确，ln 前口径），各与 gap_full 的 ρ；③x_0（embedding）层 gap 剖面。

## 技术门（fail-fast）
1. roundtrip 32/32；2. argmax 逐位锚 155×32 == P2g cases.jsonl；3. final-ln lens 恒等式（上述，全行 <0.05）；4. 形状锚 v1b 口径：frozen6 ρ(gap_series, P2b chain1 acc) ≤ −0.90。

## 判决树（按序，|ρ| 计，写入方向可正可负）
1. **TECH-FAIL**：任一门失败。
2. **SINGLE-WRITER（E1）**：恰 1 层 |ρ|≥0.85 且其余 11 层全 <0.50——振荡由单层写入。
3. **FEW-WRITER（E1）**：恰 2 层 |ρ|≥0.85 且其余 <0.50。
4. **LATE-DISTRIBUTED（E1）**：最后 4 层内 ≥3 层 |ρ|≥0.60 且无层 ≥0.85。
5. **EARLY-DISTRIBUTED（E1）**：前 8 层内 ≥3 层 |ρ|≥0.60 且无层 ≥0.85 且最后 4 层不满足上条。
6. **MIXED（D16）**：其余。

## 功效
n=155 序列相关充足；每层序列独立同 155 点。P2j 教训（分布式可判）并入：若 DISTRIBUTED 判决成立则与 P2j「γ 分布式」互证，家族可评估收束。
