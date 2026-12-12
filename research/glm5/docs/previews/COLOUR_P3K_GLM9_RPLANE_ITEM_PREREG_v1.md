# P3k 预注册：item 级旋转平面重检（高秩材料）v1

## 0. 冻结信息
- Phase: 3853；类别 E1（剖面）；零 GPU，复用 P3i（3851）材料
- 动机: P3h（3849）PLANE-FREE 基于 11 点质心构型（中心化仅约束 10 维，
  Procrustes 欠定须同构零分布校准）。P3i 材料提供 66 个 item 在 4 个 ask 下的
  **成对**状态（同一 item 跨 ask）——item 级配对把约束从 10 维提升到 ~65 维，
  是坐标架问题的高秩重检条件。
- 脚本: tests/gpt5/unaided_colour_p3k_glm9_rplane_item.py

## 1. 对象定义（冻结，v1.1 修订：已定子空间限制）
- 臂对（主判）：ask='color' 与 ask='combined'，按 item_id 配对（66 对）。
- 每层 L∈{20,39}（block 输出，npz 键 H_L{L+1}），臂内中心化 → Xa_c, Xb_c（fp64）。
- 联合子空间 P = orth(rowspace([Xa_c; Xb_c]))（r≈130）；**已定子空间修订**：
  Procrustes 在 r 维坐标中秩亏（A 秩 65 < r），自由维被任意填充且填充方式
  依赖信号结构——合成实证 E_real=212 < null p05 → 误判 R-TRIVIAL，自由维
  对置换零分布非同构。故旋转一律限制在 Qa = orth(span(Aᵀ))（65 维，
  A@Qa 满列秩、解唯一）：R = procrustes_R(A@Qa, B@Qa)，谱在 65×65 上计算。
  B 的出跨分量（ask 条件差异中超出 Xa 行空间的部分）被投影丢弃——本测量
  定义为「ask 条件变换的跨内旋转部分」，如实记录。
- 置换零分布在同一 Qa 上进行，同构性恢复。

## 2. 测量（冻结）

### M1（主判）：log R 谱集中度 c1
- c1 = 2θ_max²/E（P3d spectrum 口径），E=‖log R‖²_F。
- 零分布 N1：置换臂间 item 配对（破坏对应、保持边际与子空间），n=200。
- 判决（形状+倍数，v1.2 修订）：
  - **R-TRIVIAL**: θ_max < 0.01 rad（绝对近恒等；注：置换配对零分布的 E 天然
    大——错配产生大角度，E 对 null 的比较不是平凡性检验，v1 的
    「E_real<N1 p05」条款作废）。
  - **PLANE-LOCKED**: c1_real > N1 p95 且 adj=(c1−null̄)/null_sd ≥ 3
    ——ask 条件变换集中于少数主平面（低维坐标架对象）。
  - **PLANE-FREE-CONFIRMED**: c1_real ∈ [N1 p05, N1 p95] 且非 TRIVIAL
    ——旋转能量弥散（P3h 结论在高秩下保持）。
  - 其余 → **PLANE-INTERMEDIATE**（D16 如实并列）。
- 注（v1.1 已定子空间）：恢复的旋转角是被 span(A) 投影衰减后的跨内分量，
  合成验证：0.3 rad 单平面旋转恢复 θ_max=0.14 且 c1=0.947 集中——衰减不破坏
  集中度判据；绝对角值不作解释。
- 辅助确定性诊断（P3d 教训）：split-half（66→2×33，半样本 R 的谱 c1 一致性），
  仅报告，不设门。

### M2（描述性）：属性轴平面包含度
- 色轴平面：Ca_c/Cb_c（11 色中心化质心）cross-cov SVD 的 (u1,v1) 平面
  （P3e/P3h 口径，投影到联合子空间）。
- containment = ‖P_R1^T Q_axis‖_F²/2（log R 顶平面 vs 色轴平面）。
- 零分布：N1 生成的 null R 顶平面同法计算。

### M3（描述性）：跨层顶平面重叠
- L20 与 L39 的 log R 顶-2 平面重叠 ‖P20^T P39‖_F²/2。
- 零分布：Haar-in-subspace 参考（同维随机平面）。

## 3. 已知陷阱与预防
- fp64 全程；臂内中心化先行（DC 伪象）。
- log_matrix 用 arctan2 保虚部符号（P3d v1 bug）。
- exp_skew 用 exp(λ) 非 exp(1j·λ)（P3h bug）。
- npz 键：L{b}=block b 输出=H_L{b+1}；L0（embedding）不用。
- 行序 item-major：按 item_id 排序后配对，selftest 断言对应完整性。
- 合成场景：①单平面旋转→PLANE-LOCKED；②多平面弥散→PLANE-FREE-CONFIRMED；
  ③Xb=Xa→R-TRIVIAL；④procrustes 旋转不变性 sanity；⑤item 配对完整性。

## 4. 失败动作
- PLANE-LOCKED → P3h 的 PLANE-FREE 限定于质心级；item 级条件变换是低维旋转，
  骨架-扰动分离修订（扰动场有低维核）→ 下轮定位该平面与属性轴的关系。
- R-TRIVIAL → ask 条件近似平移，改研究条件位移向量场。
