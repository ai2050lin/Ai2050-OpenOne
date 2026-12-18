# P4286 PREREG v1 — BILINEAR_OPERATOR_LEVEL L4 双线性算子级 + 子空间校准检验

> **v1.1 修订（2026-12-16 04:59，main v1 首跑后、判决落档前冻结）**：
> v1 首跑暴露 P4285 实现缺陷——neurons.npz 的 act_l39 仅含最后一个
> chunk（16 句/8 对）而非全量 368 句（capture_neurons 的 keep_l39_act
> 逐 chunk 覆盖非累积）。受影响：P4286 A3 的 SVD/PR（v1 得 PR=4.7/8，
> 无意义）与 P4285 的 A4 ACT 门控（106/256 实际基于 8 对 sign-flip）。
> 不受影响：w_neuron（全量累积）、cos_l39（逐 chunk 相同）、w_state、
> KO 臂、集中度与对齐门——P4285 判决中除 ACT 门控外的结论维持。
> v1.1 动作：①修 P4285 capture_neurons 为全量累积（post-verdict 工具
> 修正，登记）；②GPU 重采全量 act（368 句）；③ACT 门控用 184 对复检
> （perm_utils 同口径 n_perm=2000 seed=4285），复检结果**取代** P4285
> ACT 门记录；④A3 SVD/PR/align_sv 用全量 D。v1 判决
> report_main_v1_invalid.json 留档作废。G-RANK 不变（w_neuron 全量）。

冻结时间：2026-12-16 04:45（v1）/ 04:59（v1.1 修订）。
执行：glm 线单模型；GPU 仅需加载 L39 单 block 权重 + 已冻结
P4285 neurons.npz 复算，预计 ≤10min（≤3h 直接运行合法）。
任务来源：P4285 判决 NEURON_NALIGN_HIT_DIFFUSE_ACT_GATED_NKO_SUPPORT 的
两个开放问题：①510 对齐命中是「13 维子空间的平凡几何」还是训练偏置；
②key 侧（W_up/W_gate）未做；③写入是否低秩双线性可分解。

## 1. 目的（可证伪命题）
- H1（子空间倾斜 vs 逐轴特异）：top-64 写入神经元的 W_down 列方向在
  13 类轴张成子空间 S13 中的能量份额 s=||P_S u||/||u|| 显著超随机向量
  null（E≈sqrt(13/4096)≈0.056）→ SUBSPACE_TILTED；且逐轴集中度
  max_c |cos(u,μ_c)|/s 显著超 1/sqrt(13)（均匀子子空间参考线）→
  AXIS_SPECIFIC；两者皆否 → TILT_NONE（P4285 命中需另寻解释，登记）；
- H2（key 侧门控几何）：gate/up 行向量与类轴 |cos| 超**校准 null**
  （H1 判定的子空间份额校准版，非仅随机向量 null）→ KEY_HIT；
- H3（低秩双线性）：act 差分矩阵 D（184×13696）的 top-r 神经元子集
  重构 Σ|w| 的份额：r=64 ≥60% → LOWRANK（写入=少数门控模式承载），
  否则 FULLRANK（与 P4285 DIFFUSE 一致的分布刻画）；
- H4（参与率）：D 的 SVD 参与率 PR=（Σσ)²/Σσ²，PR/184 报告
  描述性（低 PR=少数模式主导）。

## 2. 材料（全部沿用冻结管线与冻结产物）
- P4285 neurons.npz：act_l39（368×13696）、cos_l39（13×13696）、
  w_neuron、order_l39（top-1024）、pairs；种子/口径沿用；
- 模型：GLM4-9B 仅加载 L39 block（gate_up_proj/down_proj 权重）；
- 类轴：P4246 strip_axes 13 类（G-ANCHOR 逐位复现沿用 P4285 路径）。

## 3. 预注册分析（见结果前冻结）
- A1 子空间分解：S13=span({μ_c})，Q13 正交基（4096×13）；
  top-64 写入神经元（P4285 order 前 64）的 u=W_down[:,i] 归一化：
  s_i=||Q13ᵀu_i||₂；轴集中度 c_i=max_c |u_i·μ̂_c|/s_i；
  null：2000 随机单位向量同口径（s null 分布与 c 参考线 1/sqrt(13)）；
- A2 key 侧：gate 行（gate_up_proj.weight[:inter]）与 up 行
  （[inter:]）与 13 类轴 |cos|；校准 null：随机向量按其 s 值分层
  （把随机向量的 13 轴 cos 分布除以其自身子空间份额，模拟「给定
  倾斜水平下逐轴分布」）；门用校准后 z；
- A3 低秩重构：|w| 排序 top-r∈{8,16,64,256,1024} 的 Σ|w|/Σ|w|全
  曲线（P4285 已算，r=64=0.341 复核）+ act 差分 SVD 谱与 PR；
  μ_f 写入量向量的 SVD 视角：D 的奇异方向与 w 向量的对齐；
- A4 双线性重构率：D 的 top-k 奇异截断重构 Σ|D_k|/Σ|D|，k∈{1,4,
  16,64}（描述性）。

## 4. 判决门（先于 main 冻结）
- G-SUB：top-64 s_i 中位数 > null q999 → SUBSPACE_TILTED，否则
  SUBSPACE_TRIVIAL（P4285 命中=平凡几何候选，逐轴解释重审）；
- G-AXIS：c_i 中位数 > 1.5/sqrt(13)≈0.416 → AXIS_SPECIFIC，否则
  AXIS_UNIFORm（子空间内均匀）；
- G-KEY：gate 或 up 行校准后 z>q999 的行数 ≥10 → KEY_HIT，否则
  KEY_MISS；
- G-RANK：r=64 重构 ≥0.60 → LOWRANK，否则 FULLRANK；
- 全部组合均为合法判决；描述性项（PR、奇异谱、重构曲线）如实登记。

## 5. 判决命名
`BILINEAR_{SUBSPACE_TILTED|SUBSPACE_TRIVIAL}_{AXIS_SPECIFIC|
AXIS_UNIFORM}_{KEY_HIT|KEY_MISS}_{LOWRANK|FULLRANK}`

## 6. selftest 覆盖
合成 mock：Q13 投影恒等式、s/c null 分布口径、校准 z 公式、SVD/PR
恒等式、top-r 重构、G-SUB/G-AXIS/G-KEY/G-RANK 四门两支全覆盖。

## 7. 边界与登记
- value/down 侧数据复用 P4285 冻结产物（不重采）；key 侧为本相新增
  读出（同一 block 权重，无前向）；
- 校准 null 的构造方式（自身子空间份额归一）为预注册选择，若另有
  更优校准在后续相登记，不在本相事后改门；
- 单模型（glm）。
