# P6X_MLP_SUPP_CARRIER_PREREG_v1

Phase 3933 — P6x MLP 压制载体解剖：压制方向提取 + 逐块归因 + 神经元级 KO。

## 背景
- P6v（3931）：压制动力学=逐块 attention-MLP 拔河——after-attention supp_AA 为负（attention 过冲重建类几何），after-MLP supp_AM 为正（MLP 立即压回）；A 词表恢复=MLP 压制幅度平滑衰减（L4 0.120→L17 0.033），B 词表压制持续（0.201→0.120 平台）。
- 未决：①MLP 压制的**方向**是否对准类几何（压制是不是类特异的，还是泛内容加工的副产品）；②压制由**哪些神经元**承载（集中 vs 弥散）；③零化该载体是否因果抬升类几何。
- Phase C 因果退化的教训（P6v）：单块整体成分零化无单块事件→改走方向提取+神经元级归因。

## 设计（两段，A/B 双词表，TRUE_L1 64 行配对口径复用 P6v 材料）
- **材料**：与 P6v 完全一致——p6c/p6h build_rows 过滤 ptype=TRUE_L1 64 行 + ISO0 64 行实体词配对；全局固定 pad 宽度（P6h prepare_fixed 纪律）；异质宽度材料禁 packet 内 pad。
- **Phase A 方向提取与逐块归因（描述性）**：
  - 全块捕获（L0-17 步 1）四个量：AA 态、AM 态（复用 P6v 口径）、**MLP delta**（down_proj 输出在实体 span 的均值 d_full）、**attention delta**（o_proj 输出 span 均值 a_full）；ISO0 侧同口径捕获。
  - **恢复方向** v_i = c_own_iso − x_i：对 FULL 行 x=full span AM 态、c_own=ISO0 按类质心（全量）；对 ISO0 行用**留一质心**（消平凡自对齐）。v̂ 行内归一化。
  - **对齐量**：S_b = mean_i⟨d_full_i(b), v̂_i⟩（MLP 压制对齐）、T_b = mean_i⟨a_full_i(b), v̂_i⟩（attention 恢复对齐）；随机基线=N=200 随机单位向量与同一 d/a 的点积分布，z=(S−μ_rand)/σ_rand；同时报告 |d|、|a|、cos 原值（4096 维 cos 直接报告，|cos| within/cross 伪影警示不适用——单域内比较）。
  - **预测（拔河方向性）**：压制窗 L4-12 内 S_b 显著为负、T_b 显著为正；ISO0 侧 S 接近 0。
- **Phase B 神经元归因与 KO（因果）**：
  - 逐块逐神经元贡献：C_j(b) = mean_i[ hh_j(i,b) · (W_downᵀ v̂_i)_j ]，hh=该块 MLP 隐激活（span 均值）、W_down=down_proj 权重 (4096×H)。负 C_j=压制载体候选。
  - **KO 集**：每块 b∈{4..12} 取 C_j 最负的 K=256 个神经元；**KO-neg 臂**在实体 span 位置零化这些神经元激活（仅 span 位置、仅 KO 块集）；**KO-pos 臂**=同块 C_j 最正的 256 个（特异对照，预测无效或反向）；**KO-rand 臂**=同块随机 256 个（位置/数量对照）。
  - 捕获 AA/AM 逐块 r，参考 supp 剖面=Phase A NAT 前向。
  - **CARRIER-CONCENTRATED**：mean_{b∈5..12}[Δsupp(KO-neg)−Δsupp(KO-rand)] ≥ 0.02，且 KO-pos 不超 rand+0.02（特异性）；否则 **CARRIER-DIFFUSE**。
  - 下游检查：L17 AM 的 r 变化同报（不进判决）。

## 判决汇总
- 方向判决：压制窗内 S_b z≤−2 的块数 ≥5 且 T_b z≥+2 的块数 ≥5 → **TUG-OF-WAR-DIRECTIONAL**；仅一侧成立 → **HALF-ALIGNED**；均不成立 → **NON-DIRECTIONAL**（压制=泛内容加工副产品）。
- 载体判决：CARRIER-CONCENTRATED / CARRIER-DIFFUSE。
- A/B 双词表分别判决；词表对比（A 衰减 vs B 持续）在 S_b 剖面上复验。

## 纪律
- 捕获自检门 std>0+范数>5；caps 跨 packet append-再-stack（P6v freeze2 教训）；forward 包 no_grad；KO 于 down_proj 输入侧（hh）零化、span 位置掩码精确；K=256、块集、门 0.02、N=200、seed=39331 跑前固定；幅度匹配对照=KO-rand 同块同数；留一质心仅用于 ISO0 侧对齐；GPU 后台任务+输出落 .txt。
