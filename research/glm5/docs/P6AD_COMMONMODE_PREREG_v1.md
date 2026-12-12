# P6AD_COMMONMODE_PREREG_v1

Phase 3939 — P6ad：L4 MLP 巨量 delta 的公共模/类特异分解（P6x「上下文坍缩」假说检验）。

## 背景
- P6x（3933）：ISO0（实体独跑）L4 MLP delta 范数 429/331（A/B），同层 FULL 仅 0.67（~600×）——「上下文坍缩词内 L4 巨量 delta」候选机制；且 ISO0 早窗方向对齐同样强负（公共模嫌疑，平移不改 r）。
- 未决：巨量 delta 的构成——多少是**公共模**（跨行共同方向，类几何不可见），多少是**类特异**（对 16 类几何有贡献）？FULL 坍缩丢的是什么？

## 设计（A/B 双词表，TRUE_L1 64 行 + ISO0 独跑，复用 p6x.forward_cap need_full=True）
- **捕获**：L4（辅报 L2/L6/L8）MD（MLP delta，span 均值）与 AD（attention delta）范数；ISO0/FULL 双臂。
- **分解**（对 ISO0-L4 MD 矩阵 D∈R^{64×4096}，FULL 同法）：
  - 公共模份额 cm=||mean(D)||²/mean_i||D_i||²；
  - 残差 R=D−mean(D)：类 eta²（16 类组间/总方差，label shuffle N=1000 seed=39391 置换 p）；残差谱（奇异值→有效秩）；mean|cos(m,c_k)|（公共模方向与各类质心方向）。
- **判决**（门跑前固定 0.8/0.3/0.05）：
  - V1（ISO0 公共模）：cm≥0.8 → **COMMON-MODE-DOMINANT**；cm≤0.3 → **CLASS-STRUCTURED**；否则 MIXED-MODE。
  - V2（ISO0 残差类效应）：eta²≥0.3 且 p<0.05 → **RESIDUAL-CLASS-ALIGNED**；否则 **RESIDUAL-CLASS-NULL**。
  - V3（坍缩假说）：ISO cm 显著大于 FULL cm（比值≥5）且 ISO eta² ≤ FULL eta²+0.1 → **COLLAPSE-COMMON-MODE**（上下文坍缩=去公共模、类特异保留）；否则 **COLLAPSE-REJECTED**。
- 预测（P6x ISO 早窗负 z + 平移不改 r）：ISO0 巨量 delta 以公共模为主（cm 高、残差 eta² 低），FULL 小 delta 类结构占比高——COLLAPSE-COMMON-MODE。

## 纪律
- 全局固定 pad；delta 捕获门用 norm>0（P6x 纪律：norm>5 只适用状态量）；eta² 置换 seed 与门跑前固定；span 口径=p6x true_material 原口径；GPU 后台+stdout 落 .txt；判决绑定 MD（span 均值）口径注记。
