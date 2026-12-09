# COLOUR_P2J_PYTHIA_GAMDIM_PREREG_v1（Phase 3829，gap-上游家族 D12 第 2/3 轮）

**日期**：2026-12-08 17:08（CPU 轨道）
**问题**（P2i MIXED 副报延伸，家族收束判据）：'\n'−色 gap 振荡的 gain 项主载（ρ=0.7306，γ⊙x̂ 合并载体 0.8217，主导维相邻 Jaccard 0.61）。**哪个/哪些 γ 维携带振荡？维级结构是否训练恒定？「γ 加权即机制全部」是否成立？** 若成立→家族收束（第 3 轮不必开）；若维级漂移→机制是分布式/时变，同样收束（维身份追踪性价比已尽）。

## 设计（冻结）
- **材料**：chain1 32 案例（P2b 同源同序，P2i 同材料）；全 155 ckpt × 单步 forward（发射位末 token）；hook 抓 `gpt_neox.layers[-1]` 输出（pre-ln x，P2i 已验证语义）。
- **per-case per-dim 贡献**：c_d = (γ_d·x̂_d + β_d)·ΔW_d，ΔW = W_U['\n'] − W_U[best_c(case)]（11 色池，P2i 同口径；x̂=(x−μ)/σ，μ/σ 为 768 维全向量标量）。恒等式 Σ_d c_d == gap_full。
- **采集**：per-ckpt mean-over-cases → C[k,d]（155×768，float32 npz 归档）+ gap_series[k]=mean gap_full + 每 ckpt γ/β。
- **分析（冻结）**：
  1. **主排序**：退化护栏 std(C[:,d]) ≥ median(std over dims)；按 |ρ_d|=|spearman(C[:,d], gap_series)| 排序取 top-K（主 K=20，敏感性 K∈{5,50} 并列报）。
  2. **联合捕获**：ρ(Σ_{d∈topK} C[:,d], gap_series) ≥ 0.90 → topK 维捕获振荡。
  3. **稳定性**：split-half top-20（前 77 ckpt vs 后 77 ckpt，索引 0–76 vs 78–154）Jaccard + 相邻窗 Jaccard 曲线（154 对，报均值/最小值）。
  4. **身份注释（剖面，无门）**：main ckpt top-10 维的 γ_d 值、W_U[:,d] top-3 token（decode）、'\n' id 与 11 色 id 在 |W_U[:,d]| 排序中的名次（min rank within top-200）。
  5. 与 P2i top5_dims 频次集的交叉（Jaccard，对照 0.61 基线）。

## 技术门（fail-fast）
1. roundtrip 32/32；2. argmax 逐位锚 155×32 == P2g cases.jsonl；3. **逐案恒等式门**：每案 |Σ_d c_d − gap_full| < 0.05（全 155×32）；4. **形状锚 v1b 口径**：6 ckpt 冻结子集（main/96000/101000/103000/104000/106000）ρ(gap_series, P2b chain1 acc) ≤ −0.90（P2i 实测 −0.9856）。

## 判决树（按序）
1. **TECH-FAIL**：任一门失败——禁解读。
2. **DIM-STABLE（E1）**：split-half Jaccard ≥ 0.60 且联合捕获 ρ ≥ 0.90——维级结构训练恒定承载振荡，γ 加权=机制载体成立；**家族收束（第 3 轮不开）**。
3. **DIM-DRIFT（E1）**：split-half Jaccard < 0.40 且联合捕获 ρ < 0.70——无稳定小维集，γ 加权是分布式/时变；**家族收束**。
4. **MIXED（D16）**：其余——如实报告主导维与漂移程度，第 3 轮仅在「Jaccard 高但捕获低」或「捕获高但 Jaccard 低」的明确单向缺口时开。

## 功效
n=155 序列相关功效充足；split-half 各 77 点。P2b 语料去重重启混淆继续并列。Spearman 极端组放大效应并列（P2i 教训）。
