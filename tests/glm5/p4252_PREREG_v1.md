# P4252 PREREG v1 — CLASS_ATLAS_MAP 全类角度几何图谱（第一遍，零 GPU）

冻结时间：2026-12-15 09:15（main 执行前冻结；冻结后禁止改动判据）
数据来源：`tests/glm5/result/p4246_hier_strip/states_{glm,qwen}.npz`（P4246 冻结全场，40 层×636 句末列态）。
零 GPU：本相为纯离线再分析，不采任何新数据。

## 1. 目的（用户 2026-12-15 09:07 指令）
对全部现役层级材料（5 域×13 类+5 域轴=18 节点）做系统性角度几何扫描，回答"整体结构和形状"：
角度矩阵全谱、MDS 概念地图、聚类恢复、内在维度、树度性、跨模型共享性、深度剖面。

## 2. 口径（全部沿用 P4246 冻结协议，不新造）
- 轴构造：strip_axes（净身份轴，锚词 东西/事物 减除），逐字复用 p4246_hier_strip.strip_axes；
- 节点集：13 类轴 + 5 域轴 = 18 节点（P45.all_axes_nodes 全集）；
- 距离：angle = arccos(clip(|cos|,−1,1))；同时记录带符号 cos；
- 层位：主分析 L39（末层）；深度剖面 L25–L39 逐层 Q3 rho。

## 3. 预注册描述性指标（全部在见结果前冻结）
- A1 全对角度矩阵（18×18，双模型）；
- A2 经典 MDS（Torgerson 双中心化）k=2/3 坐标 + stress-1；
- A3 平均链接层次聚类 k=5 划分 vs 人类域标签的 ARI（实现内置，无 sklearn 依赖）；
- A4 18 轴 PCA 谱：participation ratio + top-3 解释比；
- A5 四点条件树度性：全部 C(18,4)=306 个四元组的 violation 中位数/欧氏距离中位数，
  置换 null（2000 次随机重排节点标签）；
- A6 跨模型 Mantel：glm vs qwen 上三角角度向量 Spearman + 置换 p（2000 次）；
- A7 深度剖面：L25–L39 逐层 pooled Q3 rho（口径同 P4246 Q3s）。

## 4. 判决门（先于 main 冻结）
- G-ANC（复现锚）：本管线复算 pooled Q3 rho 必须逐位接近 P4246 冻结值
  glm −0.23132 / qwen −0.23313（容差 ±0.005；同数据同管线，超差=REPL_BREAK 中止）；
- G-X（跨模型共享门）：A6 Mantel rho ≥ 0.40 → 地图跨模型共享；
  < 0.40 → ATLAS_DIVERGENT（地图是模型个性的）；
- 其余指标（A2–A5、A7）为描述性输出，不设通过门，禁止事后挑选叙事；
- 树度性判读（预设规则，非门）：violation 中位/距离中位 < 0.10 → TREELIKE 主导；
  0.10–0.25 → MIXED；> 0.25 → 欧氏/连续几何主导。判读规则在此冻结，结果无论落哪格都如实记录。

## 5. 判决命名
`ATLAS_{SHARED|DIVERGENT}_{TREELIKE|MIXED|EUCLIDEAN}` + 描述性附注（ARI、PR、stress 原值全列）。

## 6. 边界
- 18 节点图谱规模有限（材料约束），MDS/聚类结论限本材料谱系；
- 帧共项已按 P4246 锚词协议剥离，但只覆盖 is-a 帧系——结论不外推其他帧；
- 本相不改动现役理论正文；图谱结果供 v3.28 候选并入。

## 7. 冻结哈希
脚本与本 PREREG 的 sha256 在 freeze_sha256.txt 落盘后不得变更。
