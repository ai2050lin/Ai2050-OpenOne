# P3975 (D14) 预注册：L37 读出函数形态拆解（GLM）

- 取号: memo_phase next @ 2026-12-11 20:13:09 → **Phase 3975**
- 问题：镜像罚在 L37 输入端可拦截但不由 L37 HH 单元承载（3974 定案）。罚从 L37 出口到 loss 的路径：**残差直读（pos0 列→norm→unembedding）** vs **L38/39 attention 传播** vs **L38/39 MLP 加工**？
- 模型：GLM4-9B（镜像罚原型）；材料 NEUTRAL 32 句（smoke 6）；CE 协议逐字 p3966。

## 冻结协议（三件）

GLM 锚复现（assert）：KO16 d=−0.1078±0.02、MI@36 d=+1.7942±0.15（同 3974，KO@L4 top16=#8833 能量序、off36/mi36 同款复算）。

- **E1 位置账分账**：MI 注入仅在 pos0 列加向量。CE 按「预测列」分账：pos0 列（其预测目标=句首后继）CE 增量 vs 其余列 CE 增量。
  - ratio0 = pos0 列罚增量 / 总罚增量。
- **E2 增量归因（形态学，不设门）**：NAT/KO16/MI@36 三臂 pos0 三点捕获（xb/pp/out；本地 pos0_states3_inj 支持 MI 注入）→ 臂间 Δattn(l)=pp−xb、Δmlp(l)=out−pp 差分曲线（L37-39 窗）。
- **E3 pos0 模块断连**：MI@36 基础上，将 L∈{38,39} 的 pos0 行 attention 输出（o_proj 后 z）或 MLP 输出（hh→down 后）置零：臂 MI+noAttn@38、MI+noMLP@38、MI+noAttn@39、MI+noMLP@39 及各自无 MI 对照 noAttn@38、noMLP@38、noAttn@39、noMLP@39（共 8 臂）。

## 门（冻结阈值）

- **G-R1 直读成分存在**：ratio0 ≥ 0.2（排除纯传播零假设；形态分类：≥0.5 直读为主 / <0.2 传播为主 / 其余混合）。
- **G-R2 模块断连定位**：存在断连臂使 |d(MI+cut) − d(cut)| ≤ 0.5×pain（pain=d(MI@36)−d(KO16)），即该模块承载 ≥50% 罚。
- **G-R3 断连对照安全**：各无 MI 断连对照 |d(cut)| < 1.0（断连本身不制造与镜像罚同量级的扰动）。

## 预测

- P（主）：ratio0 高（≥0.5，直读为主）且 MLP 断连（noMLP@38 或 @39）消除 ≥50% 罚、attention 断连弱——镜像罚=L37 响应模式经残差直读+末期 MLP 加工，不经 attention 传播。
- Q（备）：ratio0 低（<0.2）→ 罚经 attention 传播全句；登记 E2 归因曲线不裁机制。

## 硬伤预算

- 断连为强干预（pos0 模块整体断连），对照臂区分「断连本身代价」与「罚消除」；但无法排除 attention 经非 pos0 列间接读 pos0 内容（key/value 通道未断）。
- 位置账分母小（pos0 列每句 1 个预测）；ratio0 噪声地板按 0.02 修正。
- 单快照单 seed；GLM 单模型（gemma 结构不同留后续）。
