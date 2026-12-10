# P6a Prereg (Phase 3900): is-a chain first battle — floor, category readout
# kinetics, additive-vs-nested composition geometry, first-cut carrier patch.

## 背景与命题
知识网络族首战（3895 §三预留入口 + 3896 A 线主线）。全部既有成功判决
共享前提：答案空间是平权可枚举类集（承载=类均值质心差子空间）。is-a 链
的类之间存在包含/偏序——若承载走 is-a 结构，线性子空间平移族不够用。
本轮第一可证伪命题：**实体表示中 L1（直接上位）与 L2（隔代上位）两个
类别因子的组合是加性的（平权类集，旧数学够用）还是嵌套/交互的（层次
几何，新数学候选）**；以及类别几何是否承载读出（patch 可转移）。

## 材料（GLM-9B，中文）
2 个 L2 组 × 3 个 L1 类 × 3 实体 = 18 实体：
- 食物：水果{苹果,葡萄,西瓜} 蔬菜{白菜,萝卜,菠菜} 饮料{可乐,牛奶,果汁}
- 交通工具：汽车{轿车,公交车,卡车} 船{帆船,轮船,渔船} 飞机{客机,战斗机,直升机}
- 抽象干扰类（仅 FALSE 臂）：乐器、玩具。
4-shot 前缀（香蕉/沙发 组合，与测试实体零重叠，是/否各 2）。
每实体 9 探针：TRUE-L1 ×1、TRUE-L2 ×1、FALSE-SIB ×2（同 L2 组兄弟类）、
FALSE-CROSS ×3（异 L2 组三类）、FALSE-ABS ×2（乐器/玩具）→ n=162。
Smoke：实体 0/7/13 → 27 行。

## 探针与 token：格式「{FEWSHOT}\n{实体}是一种{类别}吗？答：」；读出=
下一 token 是/否（**是/否须单 token，脚本断言**；实体/类别词按增量
编码 span 定位，允许多 token，边界清洁断言）。

## 门（冻结）
- G1 捕获自检：每个捕获窗跨行 std>0 且范数>5，否则 MACHINERY-FAIL。
- G2 地板：TRUE-L1 / TRUE-L2 / FALSE-SIB / FALSE-CROSS / FALSE-ABS
  各 cell acc ≥ 0.85，否则 FLOOR-WEAK（不进账本）。
- G3 L1 可分性：实体位（span 内 token 均值）类间方差比
  r_L1 = between-L1 / total ≥ 0.05（在 9 个检查层中取最大者所在层为
  主分析层 ℓ*）。低于 → READOUT-ABSENT。
- G4 承载：把 L1 对比子空间投影的真类方向（源=同实体 TRUE-L1 行，
  目标=FALSE-SIB 行）patch 到实体 span，逐窗 flip；max 窗 flip ≥ 0.10
  → CARRIER-PRESENT，否则 NO-CARRIER。
- G5 加性 vs 嵌套（v2 修订，freeze 前发现原两因子 ANOVA 不可辨识——
  L1 嵌套于 L2 非交叉设计，无误差自由度；改为嵌套因子主角度检验）：
  在 ℓ* 层，L1 质心 C（6 cell：3 L1 × 2 组）中心化后，组内偏离
  S_within = span{c − mean(own group 的 3 cell)}（≤4 维），父轴
  u = mean(食物 cell) − mean(交通 cell)（单位化）。最小主角度
  θ_min = arccos(‖Proj_{S_within}(u)‖)。
  **加性独立因子模型预言 v_L1 ⊥ v_L2 → θ_min ≈ 90°；嵌套/层级几何
  （子类方向含父轴分量）→ θ_min 小**。θ_min ≥ 60° → ADDITIVE；
  < 60° → NESTED。同时报告：各兄弟对比与父轴的 |cos| 均值、
  组内/组间兄弟对比相似度、层级单调率
  （‖μ_e−μ_own_group‖ < ‖μ_e−μ_other_group‖ 样本率）、r_L2。

## 判决树（顺序 G1→G2→G3→G4→G5）
- FLOOR-WEAK / MACHINERY-FAIL：不进账本。
- READOUT-ABSENT：G3 不过。
- CARRIER-ADDITIVE：G4 过 + ADDITIVE——平权类集加性几何承载 is-a，
  旧数学在此粒度够用（预言 A 否定、预言 B 未触发）。
- CARRIER-NESTED：G4 过 + NESTED——层次嵌套几何承载，新数学候选成立。
- GEOMETRY-ADDITIVE-NOCARRIER / GEOMETRY-NESTED-NOCARRIER：几何可分
  但 patch 无承载——P5v 悖论扩展到知识域，关系方向≠类几何，
  需关系方向新算法（3895 分支三）。

## E2 细节（v2 修订：第一版 main 实测发现结构性 no-op）
- v1（作废）：patch 实体 span，D=V@(V.T@(h_src−h_tgt))，源=同实体
  TRUE_L1 行。实测 flip 全窗恒 0.083=自然错误率、随机对照完全相同——
  **实体 span 状态只依赖前缀（因果性），源/目标行前缀相同 →
  h_src−h_tgt≡0，patch 是零向量**。教训：is-a 句中实体位表示是
  context-free 的，类别信息在类别词位。
- v2（本版）：patch 目标=**类别词位**（FALSE_SIB 行的 cat token，
  offset-mapping 定位，边界清洁断言）；D=V@(V.T@(μ_true − h_cat_row))，
  即把该行 cat 词位状态向真类质心 μ_true（该类 3 个实体在 TRUE_L1 行
  cat 词位状态的均值）沿 V 投影方向移动；V=colour_space(TRUE_L1 行
  cat 词位均值, L1 类)；α=1.0；窗 (4,8,12,16,20,24,28,32,36)；
  patch 后全序列再前向至 39，读 lg[是]−lg[否] 与 flip。
  对照：同范数随机方向臂（1 窗 ℓ*）。
- v1 的 E1 全部结果有效（floor/r_L1/θ_min/mono/kinetics 与 patch 无关）。

## 硬伤预案
单 seed 单模型；resid_ratio 门 0.30 首次设定无先例校准；材料是常识
二值判断，模型可能靠句法/否定线索而非知识； FALSE-CROSS 语句语义怪异
（苹果是一种汽车吗）可能触发分布外行为——由 FALSE-ABS 臂对照。
