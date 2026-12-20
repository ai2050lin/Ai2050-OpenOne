# P4427 PREREG v1 — FAMILIES_HELDOUT_COMP（未见组合模型家族比较）

冻结时间：2026-12-18 04:38（v1）。脚本：tests/glm5/p4427_families_heldout_comp.py。
回应 P4421 复核大任务三：**在同一冻结材料上比较候选数学模型对未见组合
的预测力**——「只有稳定预测此前没有观察过的组合，才能从描述规律升级
为机制理论」。

## 输入与协议
- H = states_glm.npz L39 网格 (3,6,3,5,4096)（同 P4425）。
- **留块协议**：90 个块=每实体×每(部分,颜色)组合，块内含全部 3 个状态
  （3 格/块）。逐块：训练=其余 267 格（LS 拟合），预测块内 3 格，
  累计 held-out SSE。**实体在训练中已知**（与 P4425 的留实体协议互补：
  那里测跨实体迁移，这里测未见组合预测）。
- 全部家族为线性参数化，drop-first one-hot，np.linalg.lstsq 逐家族
  逐块拟合（float64）。

## 家族
- F0：训练均值（基线）。
- F1：加性 μ+4 主效应。
- F2：F1+实体无关两两交互（sp/sc/pc）。
- F3：F1+全部 6 两两交互（=完全二阶=实体门控家族：实体×槽交互即
  条件化门控）。
- F3r1/F3r2：F3 拟合后，实体涉及对（se/ep/ec）拟合表经 SVD 秩-1/秩-2
  重构（**训练块内计算，无泄漏**）——低秩双线性 B_ij 家族。
- 各家族 held-out 指标=Σ块内 ||H−pred||² / SSE_F0。

## 门与判决（全分支合法）
- **G-2ORD**：(SSE_F1−SSE_F3)/SSE_F1 ≥ 0.05 → SECOND_ORDER_GENERALIZES
  else ADDITIVE_SUFFICIENT_UNSEEN（二阶交互是否携带可跨组合泛化的
  结构，直接回应 P4421 硬伤一的「未见组合预测能力尚待验证」）。
- **G-LOWRANK**：SSE_F3r2 ≤ 1.02×SSE_F3 → LOWRANK_EFFICIENT（秩-2
  压缩不损未见组合预测）else LOWRANK_COSTLY。
- 判决：`FAMV_{SECOND_ORDER_GENERALIZES|ADDITIVE_SUFFICIENT_UNSEEN}_{LOWRANK_EFFICIENT|LOWRANK_COSTLY}`。
- 锚：全网格 exact ANOVA 分量与 P4413 冻结 report 逐项 dev<5e-4；
  台账守恒 <1e-6。

## 诚实边界
- 3 格小块 held-out 估计方差大（90 块聚合缓解）；状态词长度混杂
  继承；线性家族不含非线性门控形式（候选方程 H_{l+1}=H_l+Σg_k F_k
  的检验需干预实验，登记为开放）。
- LS 家族拟合≠机制发现：只比较描述/预测力排名。
- stages: selftest(CPU synthetic) / smoke(real npz 6 blocks) /
  main(real npz 全 90 块)。
