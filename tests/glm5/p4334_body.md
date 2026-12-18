### 判决

**MODEL_PROPERTY**——gemma 残差离群是模型性质（真非加性更强），非 capture/口径伪影。P4325 三因子结论（THREEFACT_FAMILY_DOMINANT）维持。

### 方法（PREREG v1 冻结，零 GPU）

P4305/P4306 冻结 states（gemma 34×832×2560 / qwen 40×832×5120）reshape (L,4,13,4,4,W)，`anova_layer`/`energies` 从 p4306 导入逐字复用（正交构造分解；selftest 验证构造恒等式 H−rec==res 逐位 + 能量三分割 1e-8）。残差结构三度量：cell 级残差范数 Gini、top-1% cell 能量份额、cell 均值残差谱 eff_dim（90% 能量维数）。

### 结果

| 带 | gemma res | qwen res |
| --- | --- | --- |
| early | **0.500** | 0.051 |
| mid | **0.601** | 0.086 |
| late | 0.277 | 0.098 |

- 结构：gemma eff_dim=175 / Gini=0.165 / top1% cell=5.0%；qwen eff_dim=198 / Gini=0.092 / top1%=1.6%——**两模型同型弥散，gemma 仅占比高、无任何集中**（判据三条全过）。
- 新发现：gemma 非加性主要在 **early/mid 层（残差占 50-60%）**，late 反而最低（0.277）——gemma 的混合账本不是末层读出混杂，是全深度算术形态差异。
- 口径注记：本相能量求和口径 late res=0.277 vs P4306 report 0.352（该 report 为逐层平均口径），差异不改变判决。
- slot_share 度量设计缺陷登记：正交分解下残差对主效应空间恒正交，slot 条件均值恒 ≈0——该度量无信息量（判决不依赖它）。

### 理论含义

gemma 的「混合账本」（主效应 0.413/残差 0.352）确证为**全深度弥散非加性**：其类条件写入不是加性槽位场+小残差，而是从早期层起就大量偏离加性结构、且偏离本身弥散无集中点。这与 P4306 GEMELEM_MIXED、P4325 家族主导因子一致闭合：**家族差异不在「是否低维」而在「加性算术是否成立」**——qwen/glm 族=强加性槽位场，gemma=弥散非加性场（其 k 槽仍低维有效，P4320 eff_dim 2.95 系另一口径）。
