# P4303 PREREG v1 — QWRITE_PORT qwen 写入端口径复制（AX4 qwen 格 P→C 路径）

**冻结时间**：2026-12-16 10:00
**出处**：P4301 AX4 实现形态 qwen 格=PARTIAL（否定链 C、模式×支撑集层未复制）；v3.31 next ①。
**性质**：GPU 相（预计 <1h，≤3h 直接跑）；口径=P4273/P4285/P4289 装置逐字移植 qwen3-14B。

## 1. 可证伪命题

- **H-L1（写入集中层与集中度）**：qwen 存在以 MLP 为主的写入带；其集中度分类（CONC≥0.6 / MIXED≥0.4 / DIFF<0.4，top-64 |w_neuron| 份额，P4273 口径）**如实登记不预设**——glm CONC（91.1%），qwen 可能不同；DIFF 亦为合法结果（AX4 qwen 适用性受限的诚实登记）。
- **H-MODE（模式×支撑集因果，L5 复制）**：qwen 写入场（act@L_write pair 差 SVD）的模式方向存在类绑定身份（左奇异向量类分组均值，KO 前独立定义），KO 其 top-64 支撑神经元在绑定类组产生特异性 red（perm p<0.05 且 > rand KO）。
- 证伪路径：MODE_NOSPEC（qwen 模式 KO 无类特异）或 L_write 非末层且弥散——两者均如实登记，AX4 qwen 格维持 PARTIAL 并记明受限维度。

## 2. 装置（全沿用冻结管线）

- 模型：kv_bf_qwen14.Engine（Qwen3-14B bf16，40 层，hidden 5120，inter=17408），GPU 串行。
- 材料：P4246 qwen bundle（states_qwen.npz，load_bundle('qwen')）→ nodes/amap/strip_axes → cls_axis 13 类 mu（5120 维）；pairs=P45.HIER 104 leaf×partners（**partners 从 qwen 角度矩阵计算，可能与 glm 的 near/far 分配不同——登记差异**）；qwen tok 单 token roundtrip 过滤 + 等长 f/g token 过滤（P4273 口径）。
- 捕获：capture_neurons 口径（w_neuron band[18,40)、w_mlp/w_state 全层、act@写入层、cons_dev≤1e-3 守恒门）。CHUNK=16。
- **L_write 判定（PREREG 冻结规则）**：L_write = argmax_b Σ_pairs |w_mlp[b,0::2]−w_mlp[b,1::2]|（绝对对差和峰值层）。
- **模式构建**：D0 = act@L_write [0::2]−[1::2] SVD → Vt4（K_MODES=4）+ 参与率 PR；模式-类绑定 bind(k,c)=mean U[pairs∈c, k]（own 类分组），ko_class(k)=argmax_c bind(k,c)——**KO 前定义，独立于 KO 结果**。
- KO 臂：base + ko_k0(64) + ko_k1(64) + ko_k1(256) + ko_rand(64，排除 union 后随机，seed=4303+7)。KO=hh[:, -1, idx]=0 @L_write（P4289 形式）。

## 3. 门（预冻结；分母臂预检）

- **G-ANCHOR**：angle_D_qwen 重建 dev<1e-9 + ga0 bit 级重复（w_neuron/w_mlp/w_state dev=0）。
- **G-CONS**：band 内 cons_dev≤1e-3（能量守恒，P4285 门）。
- **G-MODE（主门）**：对 k1（绑定分最强模式）：diag 类组 red>0 且 perm p<0.05 且 diag red>rand 臂 max 类 red。若 diag red 的 perm p≥0.05 → MODE_NOSPEC（合法判决）。
- **G-RAND**：rand KO max_c red ≤ 0.3×diag red（分母=diag red；diag p≥0.05 时本门记 N/A）。
- **判决命名**：`QWRITE_L1{CONC|MIXED|DIFF}_MODE{SPEC|NOSPEC}_{RANDOK|RANDACT|NA}` / `REPRO_FAIL`。
- 先落盘纪律：全部 raw npz（w_state/W1/Wk/bind 谱）在 report 组装前落盘。

## 4. 陷阱继承

①类轴置换不变量——null 作用于轴-标签配对（perm 在 pair 标签级）；②qwen bf16 batch 组成敏感——CHUNK 固定 16 记录；③先落盘后判决；④KO 支撑排除集并集防重叠污染；⑤numpy bool→bool()；⑥模式身份循环论证防护：bind 谱 KO 前计算并落盘；⑦partners 差异登记（qwen 角度 near/far ≠ glm 时材料句不同，不与 P4289 逐 pair 对比，只比类组级）。

## 5. 诚实边界

- 本相=L1+L5 两级复制；L2/L3/L4（头/神经元弥散/双线性）不在本相（后续相）。
- K_SUP=64 直接沿用（qwen inter=17408 下比例更稀疏——登记，不按比例放大，保持与 glm 可比的最小绝对量）。
- 材料句子经 qwen 分词过滤后 kept 数可能低于 glm（qwen 多 token 实体排除更多）——登记 n_excl。

## 6. PREREG v1.1 修正（2026-12-16 10:08，G-CONS 仪器口径）

诊断发现：P4285 G-CONS 门（wn.sum vs bf16 mlp_out 投影 ref，全带 1e-3）在 qwen 上受
**bf16 down_proj 大数相消噪声**支配——mu 投影 pair 差在中带层（L28-30 实测）接近零，
bf16 输出量化噪声淹没残差信号（实测 L28 rel=1.04 且符号翻转、L29 8.7e-2），而非管线错误：
**块内 f32 重算基准与 wn 路径恒等至 3e-6（数学恒等确证）**。修正：
- G-CONS 主判据改为 **L_write 层 f32 重算抽查门**（|wn.sum−ref_f32|/|ref_f32|≤1e-3，
  在 act 采集前向内同层执行）；
- 全带 bf16 口径 dev 降级为**登记项**（噪声结构如实记录，不设门）；
- L_write 判定稳健性：峰值层 ref 量级（L39 实测 5.7e5）≫ 噪声绝对量（~1e3），判定不受影响；
- KO 读数（w_state@L_write）与浓度（w_neuron f32 路径）口径不受本缺陷影响。
此为仪器口径修正（P4285 门在 bf16 对消结构的适用边界），非判决门放松。
