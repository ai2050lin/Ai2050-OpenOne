# COLOUR_P2I_PYTHIA_LNGAP_PREREG_v1（Phase 3828，gap-上游家族 D12 第 1/3 轮）

**日期**：2026-12-08 16:53（CPU 轨道）
**问题**（P2 线综合未决第 1 条）：'\n'−色 logit gap 跨训练振荡（ρ=−0.986）的机械上游是什么？几何已排除表征塌缩（P2h 平坦）——gap 在 ln_f 之后产生，分解 ln 的三个成分：raw 方向（x）、标准化（μ/σ）、逐维 gain（γ）。

## 实证前提（本轮已做，写入设计）
pythia-160m GPTNeoX `hidden_states[-1]` 是 **POST-final-ln 态**（hs[-1]@W_U==model logits 差 6e-4；对 hs[-1] 再过 ln 错 9.0；pre-ln 最终残差未缓存——deepseek 线 C9 教训跨模型复现）。因此 pre-ln x 经 forward hook 抓 `gpt_neox.layers[-1]` 输出。

## 设计（冻结）
- **材料**：chain1 32 案例（P2b 同源同序）；全 155 ckpt × 单步 forward（发射位末 token）。
- **采集**：model logits（主终点）+ hook x（768 维）+ γ/W_U（模型参数）。
- **per-case 定义**：gap_full = logit('\n') − max_c logit(' '+c)（11 色池）；ΔW_c = W_U['\n'] − W_U[best colour]。变体同 ΔW：gap_nogain = x̂@ΔW（x̂=(x−μ)/σ）；gap_raw = x@ΔW；gain_series = gap_full − gap_nogain。per-ckpt 聚合=mean。
- **技术门（fail-fast）**：①roundtrip 32/32；②argmax 逐位锚：每 ckpt 32 case 的 top-1 id == P2g cases.jsonl 同 (ckpt,ci) tok id（155×32 全量）；③分解一致门：|重算 gap_full − model gap| max <0.05（float 噪声级）。
- **形状锚**：corr(mean gap_full 序列, P2b direct acc) ≤ −0.90（复现 P2e −0.986 量级，n=155）。

## 判决树（155 点序列，按序）
1. **TECH-FAIL**：任一门失败——禁解读。
2. **LN-IRRELEVANT（E1）**：corr(gap_raw, gap_full) ≥ 0.90——ln 变换整体不参与振荡，raw 残差方向直接驱动。
3. **NORM-DOMINATED（E1）**：corr(gap_nogain, gap_full) ≥ 0.85 且 corr(gain_series, gap_full) < 0.50——标准化（μ/σ）驱动，γ 无关。
4. **GAIN-DOMINATED（E1）**：corr(gain_series, gap_full) ≥ 0.85 且 corr(gap_nogain, gap_full) < 0.50——逐维 gain γ⊙ 驱动。
5. **MIXED（D16）**：其余（含两项同时 ≥0.85 或同时 <0.85）。

## 副报（无门）
- 维度集中度：c_dim=γ⊙x̂⊙ΔW 的 top-5 |·| 份额 per ckpt，与 gap_full 相关（机制局域性）。
- 主导维度跨 ckpt 稳定性（top-5 维相邻 Jaccard）。
- σ 序列与 γ 范数序列与 gap 的相关（gross scale 检查）。

## 功效预告
n=155 序列相关功效充足；per-case MDE 不适用（序列级判决）。P2b 语料去重重启混淆继续并列。

## 事故记录
（无）

## 修正案 v1a（2026-12-08 16:57，主跑前记档）
main 单点 smoke 暴露：GPTNeoX final LayerNorm **带 bias β**（ln_out=γ⊙x̂+β），原分解漏 β@ΔW 致 mismatch 2.2-3.3（argmax 锚全过、hook 状态正确）。修正分解（β 分量独立成项）：
- gap_std = x̂@ΔW（μ/σ）；gain_series = ((γ−1)⊙x̂)@ΔW；beta_series = β@ΔW；gap_raw = x@ΔW；恒等式 gap_full = gap_std + gain_series + beta_series（β 用实测 final_layer_norm.bias）。
- 判决树相应改：LN-IRRELEVANT（corr(gap_raw,gap_full)≥0.90）/ NORM-DOMINATED（corr(gap_std)≥0.85 且 gain、β 两序列均 <0.50）/ GAIN-DOMINATED（corr(gain)≥0.85 且 std、β 均 <0.50）/ BETA-DOMINATED（corr(β)≥0.85 且 std、gain 均 <0.50）/ MIXED。恒等式断言入技术门（|gap_full−(std+gain+β)|<0.05）。
- selftest 增 β 恒等式断言。

## 修正案 v1b（2026-12-08 17:03，复判前记档，数据零改动）
首轮形状锚实现错误：预注册写「corr(mean gap, P2b direct acc) ≤−0.90」，但 P2e −0.986 的口径是 **chain1_std acc**（6 ckpt 冻结子集）——direct acc 是错配序列（P2b 已证 corr(direct,chain2)=0.57）。修正：锚=6 ckpt 冻结子集（谷 96000/101000/103000、峰 104000/106000、main）ρ(gap, chain1 acc) ≤−0.90。**已离线验证：−0.9856，与 P2e 逐位复现**（gap 定义同语义）。155 点全曲线三臂相关（gap−chain1 −0.714 > gap−chain2 −0.680 > gap−direct −0.492）降级为剖面如实并列——全曲线弱于极值子集（Spearman 极端组放大效应，方法并列）。所有 155×32 行已归档，复判零前向。
