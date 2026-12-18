# P4273 PREREG v1 — WRITE_OPERATOR_DECOMP 组件归因 + 头子空间对齐

冻结时间：2026-12-16 00:35（main 执行前冻结；冻结后禁止改动判据）
执行：主 agent 按 12-15 会话授权运行（glm 线单模型串行；预计 ≤2h，≤3h 直接运行合法）。
本相任务来源：用户 2026-12-16 00:31 提问「类知识写入是统计原理还是神经元级结构，如何下探破解」；
主答为五级下探阶梯，本相执行 L1（组件归因）+ L2（头 OV 子空间对齐）+ L2.5（子空间 KO）。

## 1. 目的（可证伪命题）
质心轴 μ_f 注入恢复全类效应 98.6%（P4156）证明轴是因果对象，但「哪个参数/组件实现了
沿 μ_f 的写入运算」未破。本相检验命题：
- H1（组件集中）：沿 μ_f 的写入效应（Δh·μ_f）集中于少数层×单一组件（attention 或 MLP），
  而非全组件弥散；
- H2（低秩 OV 实现）：至少一个头的 W_OV 输出子空间存在与 μ_f 显著对齐的秩-1 方向
  （对齐度超随机 null 的 q999）——即「轴不是被存储，而是被 W_OV 的奇异方向现场计算」；
- H3（子空间因果）：KO 该对齐子空间按预测削减轴写入量。H3 失败仅限定命题为
  ALIGN_OBS_ONLY（对齐仅观察级），不否定 H1/H2 的观察结果，如实记录。

## 2. 材料（全部沿用冻结管线，不新造口径）
- 模型：GLM4-9B（glm 线现役），CUDA 本地，单模型串行；
- 类轴：P4246 strip_axes 净身份轴（锚词 东西/事物 减除），从
  `tests/glm5/result/p4246_hier_strip/states_glm.npz` 冻结数据重算，逐位复现 P4252 管线；
- 句料：P4246 冻结帧系（636 句），13 类；
- 对照臂（错类换词）：对每句取 2 个固定伙伴类 g1/g2 = P4252 冻结角度矩阵中该类的
  最近邻与最远邻（确定性派生，非事后挑选）；换词后 token 数不等的对子排除并登记数量；
- 读出位置：句末列（last position），fp32 捕获；
- 批次敏感性控制：同对 (f,g) 两句同批前向（P4124 bf16 批组成教训），另做批组成
  自检臂（同句双批组成，|Δ(h·μ_f)| 报告值，超 0.13 量级登记）。

## 3. 预注册分析（见结果前冻结）
- A1 写入量定义：W(f→g) = (h^f − h^{g})·μ_f，h 为层 ℓ 出口残差态（末列）；
- A2 组件分解：钩子捕获 L18–L39 每层 attention 逐头残差贡献 oh_{ℓ,h} 与 mlp 输出，
  w(ℓ,c) = mean_pairs (out_c^f − out_c^g)·μ_f；守恒自检：Σ_c w(ℓ,c) 与 A1 全态差
  相对误差 ≤1e-3（selftest 必测）；
- A3 集中度分类（预设规则，非通过门）：顶层（最大 |w| 层）top 组件份额
  ≥0.6 → CONCENTRATED；0.4–0.6 → MIXED；<0.4 → DIFFUSE；
- A4 OV 对齐：写入带内逐头 W_OV^{ℓ,h}=W_O^h·W_V^h 的 top 奇异方向 u 与 μ_f 的
  |cos|；null = 2000 个随机单位向量同口径；报告 z 与 q999；
- A5 子空间 KO：对 q999 命中的头，在其残差贡献中投影剔除 u 方向，重跑类句前向；
  轴写入削减率用 P4143 位移口径 (after−base)/nat，禁绝对水平口径（P4151 教训）。

## 4. 判决门（先于 main 冻结）
- G-ANCHOR（复现锚）：本管线重算 13 类轴间角度矩阵必须逐位等于 P4252 冻结值
  （容差 ±1e-6；超差 = 管线断裂，中止排查，禁续跑）；
- G-ALIGN：≥1 个头 |cos(u, μ_f)| > null q999 且该头位于写入带 top-10 写入头
  → ALIGN_HIT；否则 ALIGN_MISS（H2 判负的限定形式：本材料谱系内未检出秩-1 OV 实现）；
- G-KOSUB：ALIGN_HIT 头的子空间 KO 使轴写入量削减 ≥10% → KOSUB_SUPPORT；
  <10% → KOSUB_OBS_ONLY；
- A3 集中度为分类规则非门；无论落哪格如实记录，禁事后挑选叙事。

## 5. 判决命名
`WRITE_DECOMP_{ATTN|MLP}_{CONCENTRATED|MIXED|DIFFUSE}` + `ALIGN_{HIT|MISS}` +
`KOSUB_{SUPPORT|OBS_ONLY}`，全部组合（含 ALIGN_MISS）均为合法判决，无「失败即弃跑」分支。

## 6. selftest 覆盖（先于 main，教训：必须覆盖全部门分支）
合成 mock 数据驱动：守恒自检、G-ANCHOR 超差中止分支、CONCENTRATED/MIXED/DIFFUSE
三格、ALIGN_HIT/MISS 两格、KOSUB 两支、换词 token 数不等排除分支、批组成自检臂。

## 7. 边界与登记
- 单模型（glm）；qwen 复制为独立后续相，不在本相混跑（GPU 单模型纪律）；
- 本相只做 L1+L2+L2.5；L3 神经元级（MLP key 对齐）与 L4 双线性算子级为后续相；
- ALIGN_MISS 不推翻质心轴因果性（P4156 注入结果独立成立），仅限定参数实现形态；
- 判决与原始值落盘 `tests/glm5/result/p4273_write_op_decomp/report_main.json`，
  per-sentence 原始 w 值必须保存（P4157/4158 漏存教训）；
- 脚本路径 `os.path.dirname(os.path.abspath(__file__))` 锚定；进度日志逐行 flush。

## 8. 冻结哈希
脚本 sha256 在 freeze_sha256.txt 落盘后不得变更；本 PREREG 冻结后禁改判据。
