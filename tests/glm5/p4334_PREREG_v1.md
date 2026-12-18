# P4334 PREREG v1 — gemma 残差离群复核（2026-12-16 20:10 冻结）

## 1. 问题

P4325 三因子分离中 gemma3-4b frac_res=0.352 为五模型离群（qwen 族 0.096-0.104）。
**模型性质（真非加性更强）还是 capture/口径伪影？**零 GPU，P4305/P4306 冻结
states+anova_layer 逐字口径。

## 2. 数据（零重采）

- `p4306_gelem_factorial/states_gemma.npz` (34,832,2560)、`vectors.npz`、`inter_band.npz`
- `p4305_qelem_factorial/states_qwen.npz` (40,832,5120) 同构对照
- 分解函数 `anova_layer`/`energies` 从 p4306 导入逐字复用（正交构造分解）。

## 3. 分析（全部零 GPU）

1. **逐层残差占比曲线**（e_res/tot）两模型并排，带对齐按各自 BANDS。
2. **残差结构**（late 带汇总）：
   a) 残差逐 slot 条件化：res 按 q/e/c/k 各槽位水平的残差方差份额（哪些水平携带残差）；
   b) 残差向量谱：resf (NCELL,W) top-20 奇异值谱 + eff_dim（90% 能量维数）；
   c) cell 级残差范数分布（Gini/集中度），对比两模型形态。
3. **判据（预注册）**：
   - gemma 残差谱/形态与 qwen 同型（弥散、无单点集中）且仅占比高 →
     **MODEL_PROPERTY**（真非加性更强，gemma 混合账本结论维持）；
   - 残差集中于特定槽位水平或少数 cell（top-1% cell 携带 >30% 残差能量，
     或单 slot 水平 >50%）→ **CONCENTRATED_ARTIFACT_CANDIDATE**（口径/材料
     伪影候选，需进一步 GPU 定位）。
4. 附加（非门）：qwen 与 gemma 残差与 pair-interaction 的相关（残差是否即
   高阶交互的代理）。

## 4. 边界

- 只覆盖 P4305/P4306 冻结材料与层带；不重采、不换读出层。
- anova 口径=P4306 逐字（orthogonal constructive decomposition）。
