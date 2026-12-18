# P4285 PREREG v1 — NEURON_LEVEL_WRITE_DECOMP MLP 神经元级写入分解（L3）

冻结时间：2026-12-16 04:20（main 执行前冻结；冻结后禁止改动判据）。
执行：glm 线单模型串行；预计 ≤30min（≤3h 直接运行合法）。
任务来源：P4273 判决 WRITE_DECOMP_MLP_CONCENTRATED（L39 MLP share=0.911，
attn 头合计 ~9%）+ ALIGN_HIT_KOSUB_OBS_ONLY（OV 对齐非因果）——「μ_f 的写入
与读出实现都不经 attention OV 电路，参数实现指向 L39 MLP 神经元」；本相为
五级下探阶梯的 L3（神经元级），L4 双线性算子级为后续相。

## 1. 目的（可证伪命题）
- H1（神经元写入集中）：L39 层 MLP 沿 μ_f 的逐神经元写入效应集中于少数
  神经元而非 13696 全体弥散；
- H2（读出方向对齐）：至少一个写入 top 神经元的 down_proj 读出方向
  W_down[:,i] 与某类轴 μ_c 的 |cos| 超随机 null 全族最大值（族控多重比较）
  → NALIGN_HIT：「轴写入由特定神经元的读出方向实现」；
- H3（激活侧门控）：top 写入神经元的 f/g 激活差均值方向性显著（sign-flip
  置换，perm_utils 口径）→ ACT_GATED：写入不是纯读出几何，激活侧有类条件
  差异供给；
- H4（神经 KO 因果）：KO L39 top-64 写入神经元（末列激活置零）使 L39 轴
  写入量（signed）削减 ≥10%（red_abs 口径，P4273 v1.1 修订语义）→
  NKO_SUPPORT。

## 2. 材料（全部沿用冻结管线，不新造口径）
- 模型：GLM4-9B（glm 线现役），CUDA 本地，单模型串行；
- 类轴与句料：与 P4273 完全同源——build_pairs()（104 leaf 对 × 2 伙伴类
  = 208 句对），P4246 strip_axes 净身份轴，P4252 角度矩阵锚逐位复现；
- token 数不等对排除并登记（P4273 同口径）；
- 读出位置：句末列；μ_f：f/g 两句共用 f 类轴（P4273 mu_per_sent 口径）；
- 批次敏感性：G-A0 双前向逐位复现（6 句 ×2，dev=0）。

## 3. 预注册分析（见结果前冻结）
- A1 神经元分解：写带 L18–L39 逐层，w(ℓ,i) = mean_pairs
  [(act_i^f − act_i^g) · (W_down[:,i]·μ_f)]；守恒自检 Σ_i w(ℓ,i) 与
  mean_pairs (mlp_out^f−mlp_out^g)·μ_f 相对误差 ≤1e-3（逐层）；
- A2 集中度：L39 Σ|w| 口径 top-64/13696 share；分类（预设规则非门）：
  ≥0.6 CONCENTRATED / 0.4–0.6 MIXED / <0.4 DIFFUSE；share 曲线
  k∈{8,16,64,256} 描述性；
- A3 读出对齐：写带逐层 W_down 列归一化与 13 类轴 cos；null=2000 随机
  单位向量（4096 维）与 13 类轴 cos 的池化分布；
  **主门族控**：仅限 L39 top-64 写入神经元 × 13 类族（832 比较），
  阈值 = 2000×13 null |cos| 的最大值；全带计数仅描述性登记（q999 下
  期望假阳性 ~3900，不作门）；
- A4 激活门控：L39 top-256 写入神经元的逐对激活差 d_i(p)=act_i^f−act_i^g，
  sign-flip 置换检验（perm_utils.signflip_perm_p，n_perm=2000，seed=4285，
  双侧），FDR≤0.05 的神经元数登记；门（G-ACT）：top-256 中 ≥10% 神经元
  p_fdr≤0.05 → ACT_GATED；
- A5 神经 KO：L39 末列 top-64（Σ|w| 序）神经元激活置零（仅末列，口径与
  P4273 KO 一致）；对照臂=同层随机 64 神经元（seed 4285+7，排除 top-64）；
  剂量 K∈{16,64,256} 描述性；指标（P4273 v1.1 修订语义）：
  nat = L39 signed 轴写入量均值（KO 前）、after = KO 臂、base = 对照臂；
  red_abs=(nat−after)/|nat|（门判据）、red_spec=(base−after)/|nat|、
  rec_disp=(after−base)/|nat|（P4143 位移口径参考）；
  若 NALIGN_HIT：追加 KO top-16 对齐神经元臂（对齐 vs 写入量两套 KO 目标
  的对位）。

## 4. 判决门（先于 main 冻结）
- G-ANCHOR：角度矩阵逐位复现 ≤1e-6（沿用；超差中止禁续跑）；
- G-CONS：逐层神经元守恒 ≤1e-3（超差=分解实现断裂，中止排查）；
- G-NALIGN：族控阈值命中 ≥1 → NALIGN_HIT，否则 NALIGN_MISS；
- G-ACT：FDR 显著比例 ≥10% → ACT_GATED，否则 ACT_DIFFUSE；
- G-NKO：red_abs ≥0.10 → NKO_SUPPORT，否则 OBS_ONLY；
- A2 集中度为分类规则非门；全部组合均为合法判决，无「失败即弃跑」分支。

## 5. 判决命名
`NEURON_{NALIGN_HIT|NALIGN_MISS}_{CONCENTRATED|MIXED|DIFFUSE}_
ACT_{GATED|DIFFUSE}_NKO_{SUPPORT|OBS_ONLY}`

## 6. selftest 覆盖（先于 main，教训：必须覆盖全部门分支）
合成 mock 驱动：守恒恒等式、集中度三格、NALIGN 两格、ACT 两格（含
perm_utils 复用纪律）、KO 三指标公式与门两支、G-ANCHOR 超差中止分支、
token 排除分支、末列置零索引 mock。

## 7. 边界与登记
- 单模型（glm）；本相只做 L3；L4 双线性算子级（W_down×W_up 外积结构）
  为后续相；
- KO 仅末列口径限定登记（与 P4273 一致）；流经后续层的传播效应不在
  本相范围（L39=末层，末列状态即 lm_head 前态，口径自洽）；
- perm_utils 复用纪律：ACT 门禁内联手写置换。
