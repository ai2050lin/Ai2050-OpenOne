# P6AE_RECOVERY_NEURONS_PREREG_v1

Phase 3940 — P6ae：恢复侧正贡献神经元解剖（P6x KO-pos −0.033 的结构：共享 vs 类特异）。

## 背景
- P6x（3933）Phase B：L4-12 每块 top-256 负贡献（压制侧）KO 无效应（弥散）；**正贡献（恢复侧，C_j=mean(hh·(W_downᵀv̂)) 为正）KO 因果降 r −0.033**（A/B 一致超门 0.02）——恢复侧部分集中。
- 未决：恢复侧神经元是**跨类共享集**（公共恢复机制）还是**类特异集**（每类自己的恢复子网）？块分布如何？

## 设计（A/B 双词表，TRUE_L1 64 行，复用 p6x.forward_cap contrib/ko_map 机件）
- **逐类贡献**：对每类 c（4 行子集单独前向，iso_centroids 用该类 v̂），C_{b,c,j}=mean_{rows∈c}(hh·(W_downᵀv̂_c))，L4-12 每块。全局 C_{b,j}=P6x 口径（全行均值）。
- **解剖指标**：
  1. 块分布：全局 top-256（正）在 L4-12 的块间分布与集中度；
  2. 跨类共享：类间 pairwise Jaccard(top-256 正) 均值 vs 匹配随机基线（同块同 K 随机集，seed=39401，N=20）；
  3. 共享度随块的走势。
- **因果 KO 臂**（ko_map=hh span 位置清零，NAT 对照，r=r_of(AM)）：
  - KO-GLOB：全局 top-256（P6x 复现）；
  - KO-CLS：每行清其**自身类**的 top-256（4 行/类集）；
  - KO-RAND：随机 256（3 seed）。
  - dr(b)=r_nat(b)−r_arm(b)，主窗 L4-12 均值。
- **判决**（门跑前固定 3×/1.5×/0.01）：
  - V1 共享：mean pairwise Jaccard ≥3× 基线 → **SHARED-RECOVERY-SET**；≤1.5× → **CLASS-RECOVERY-SETS**；之间 → PARTIAL-SHARED。
  - V2 因果归属：dr_CLS−dr_RAND > dr_GLOB−dr_RAND+0.01 → **CLASS-SCAUSED**（类特异恢复子网）；否则 → **GLOBALLY-CAUSED**。
  - V3 压制侧对照（负贡献）：KO-neg 全局 top-256 复现无效应（|dr−dr_rand|<0.02）→ 管道一致性确认。
- 预测：若恢复=fewshot 场供能的公共读出（P6y），预期共享集主导（SHARED-RECOVERY-SET + GLOBALLY-CAUSED）；若每类自建子网（P6t 词内自建侧）则类特异。

## 纪律
- 全局固定 pad；v̂ 用 ISO0 留一质心（P6x 原口径）；KO 索引=span 位置×神经元外积广播（P6x 修）；门与 seed 跑前固定；逐类前向 16×4 行与全量前向的 contrib 一致性断言（|C_glob−mean_c C_c|<1e-6，类均衡时恒等）进 selftest；GPU 后台+stdout 落 .txt。
