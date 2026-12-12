# COLOUR_P2L_PYTHIA_PARAMCHAN_PREREG_v1（Phase 3831，参数通道家族 D12 第 1/3 轮）

**日期**：2026-12-08 17:56（CPU 轨道）
**问题**（P2i/j/k 三角闭合后的直接量化）：振荡在「参数 γ 演化×稳定激活载体」乘积中——但 γ/β/W_U 参数演化与激活演化各自贡献多少？**冻结激活、只让参数演化，gap 还振荡吗？**（反事实分解）γ 参数演化是否有相变（去重重启混淆的参数侧证据）？

## 设计（冻结）
- **材料**：chain1 32 案例（同源同序）；全 155 ckpt × 单步 forward（发射位末 token）；hook 抓最后 block 输出 x（P2i 已验证语义）。**只存派生序列，不归档 x 全量**。
- **per-ckpt 采集**：γ[k]、β[k]、W_U[k]；best_c[k]（该 ckpt 发射位 argmax 色）；x̂_k=ln 归一化（自身 μ/σ）。
- **反事实序列（主终点）**：
  - gapA[k] = (γ[k]⊙x̂_main + β[k])@dW_main——**激活冻结 main，参数演化**；
  - gapB[k] = (γ_main⊙x̂_k + β_main)@dW_main——**参数冻结 main，激活演化**；
  - gap_full[k] = 模型 gap（主锚）。
  - 口径冻结：x̂_main 为 main ckpt 32 案激活（自身 μ/σ）；dW_main = W_U_main['\n'] − W_U_main[best_c_main]（逐案）。
- **主统计**：ρA = spearman(mean_case gapA 序列, gap_full 序列)；ρB 同理。n=155。

## 技术门（fail-fast）
1. roundtrip 32/32；2. argmax 锚 155×32 == P2g cases.jsonl；3. **main 恒等式门**：ln(γ_main⊙x̂_main+β_main)@dW_main 双向差 == model gap（main ckpt 逐案 <0.05，A/B 在 main 处与模型一致）；4. frozen6 形状锚 ρ(gap_full, P2b chain1 acc) ≤ −0.90。

## 判决树（按序）
1. **TECH-FAIL**：任一门失败。
2. **PARAM-CARRIES（E1）**：ρA ≥ 0.70 且 ρB < 0.50——参数演化直接承载振荡，激活演化非必需；与 P2k（激活流不携带）互证。
3. **ACT-CARRIES（E1）**：ρB ≥ 0.70 且 ρA < 0.50——激活演化承载；与 P2k 表面冲突，触发排查优先（激活的哪个成分）。
4. **CO-DRIVEN（D16）**：ρA ≥ 0.50 且 ρB ≥ 0.50——乘积双侧共同驱动（与 P2j 分布式结论一致）。
5. **MIXED（D16）**：其余。

## 副报（无门）
1. γ 相邻变化率曲线 ||γ[k]−γ[k−1]||/||γ[k−1]||；尖峰（>全曲线中位数 5 倍）位置与 P2b 24 谷列表并列（相变剖面，去重重启混淆的参数侧证据，禁单因归因）。
2. ρ(||γ[k]||, gap_full)；ρ(||W_U['\n']||, gap_full)；ρ(||dW_main||, gap_full)。
3. gapA/gapB 的 frozen6 子集剖面。

## 用词约束
E1 剖面；反事实分解是「冻结对照下的同步性」，非因果干预（无权重改写）；去重重启混淆继续并列禁单因。若 PARAM-CARRIES 成立→与 P2i/j/k 四角闭合，参数通道家族可评估收束（第 2 轮仅在有明确单向缺口时开）。
