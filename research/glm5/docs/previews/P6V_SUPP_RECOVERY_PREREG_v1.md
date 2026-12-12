# P6V_SUPP_RECOVERY_PREREG_v1

Phase 3931 — P6v 压制解除机制定位：恢复发生在哪层、哪个子层成分（attention vs MLP）。

## 背景
- P6q（3927）：上下文对实体类几何的压制在 A 词表 L4 峰 0.12→L8 后衰减至 0.02-0.04（恢复），B 词表持续（0.11-0.14）——恢复能力词表依赖。
- 未决：①恢复的确切层位（P6q 网格步 2 太粗）；②恢复由 block 的 attention 还是 MLP 子层承载；③恢复是否因果需要该成分。

## 设计（三段，A/B 双词表）
- **材料**：TRUE_L1 子集 64 行/词表（p6c/p6h build_rows 过滤 ptype=TRUE_L1，实体-真类 probe，与 ISO0 64 行实体词配对；supp 口径=配对 probe 下的 r_iso0−r_full_true，与 P6q 全量口径数值不必相等但方向一致——报告对照）。
- **Phase A 细粒度剖面**：ISO0 与 FULL-TRUE 全块捕获（L0-17 步 1），r 逐层；supp(l)=r_iso0(l)−r_full_true(l)；恢复事件=相邻层 supp 下降 ≥0.03。
- **Phase B 子层归因**：每块两个捕获点（after-attention AA / after-MLP AM），轨迹 AM(b-1)→AA(b)=block b 的 attention；AA(b)→AM(b)=block b 的 MLP。归因规则：Δsupp ≤ −0.03 的 transition 记到对应成分。
- **Phase C 因果**：对 Phase B 归因块做单块成分零化（zero 全 32 head attention 或 zero MLP 输出），参考层 L12 的 r：Δr_b=r_ref(NAT)−r_ref(ablate-b)；对照=同型零化于 block 1（压制前）。
  - **BLOCK-CAUSAL**：max_b(Δr_b) − Δr_ctrl ≥ 0.03 → 恢复计算位于该块该成分。
  - **RECOVERY-COMPONENT-INDEPENDENT**：max_b(Δr_b) ≤ 0.03 或 ≤ Δr_ctrl → 恢复非单块成分承载（分布式/状态自身弛豫）。
  - B 词表同协议跑对照（预测：无恢复事件→无归因块→Phase C 只跑对照）。

## 纪律
- 捕获自检门 std>0+范数>5；r_between 16 标签（每类 4 点非平凡）；zero 于子层输出注入残差前；NAT/消融同批材料；门跑前固定；Phase C 块选择规则固定（Phase B 归因块，无则只跑对照）。
