# P6f（3910）预注册：cat-span vs 实体 span 类读出层分布对照 + cat 侧树几何复现

## 查重回执
P6a（3900）/P6b（3903）/P6c（3907）/P6d（3908）/P6e（3909）为 is-a 线现役记录；cat-span 层分布对照无先例。本轮 = P6e next ①（l* 晚移解释）+ 顺带 cat 侧树几何复现（P6e 结论 1 的独立轴之一）。

## 背景与假设
- P6c：实体 span 类可分性 r_ent 峰值 l*=38（r=0.5113），16 类下从 P6b 的 L2（r=1.0，6 类）晚移且大幅衰减。
- H-LATE：实体 span 早期 context-free（P6a：同前缀→同状态），类别几何早期只在 cat 词位承载（P6a：cat 词位 L4 可写）；16 类下实体嵌入类聚类弱 → r_ent 峰被推迟到检索域重建（L36-38）。cat span 的类可分性 r_cat 应显著早峰且强于 r_ent。
- H-CATTREE：树几何（父轴-组内对比正交）是类表征性质，应在 cat span 类质心 C0_cat 上独立复现（v2 门）。

## 协议
- 材料/前向：P6c 冻结材料（64 实体 1088 行）原样重跑 capture（CHECK_LAYERS=range(2,40,2)，实体 span + cat span + 答案位，BATCH/Engine 复用 p6c 冻结链）。
- 剖面：r_ent(L)=r_between(实体 span 均值, 实体真类标签)；r_cat(L)=r_between(cat span 均值, 探针类标签 r['cat']——cat token 几何按其表面类)。l*_ent / l*_cat = 各自 argmax（未舍入、并列偏大层）。
- cat 侧树几何：C0_cat = l*_cat 层 cat span 类质心（16×4096，按探针类），v2 门 = θ_cat ≥ θ_cat_null95+5° 且 p<0.01（N=20000，P6e 冻结机器）；CROSS-SUPPRESSED 次级判据同 v2。
- 判决门（预注册）：
  - **EXPLAIN-LATE ⟺ l*_cat < l*_ent 且 max(r_cat) > max(r_ent)**；否则 NOT-EXPLAINED。
  - **CAT-TREE-ROBUST ⟺ v2 门过**；CAT-TREE-NULL 否则。
- 副产物存档：C0_cat + g_of_l1 + 零分布数组入 native_states_cat.npz。

## 边界
- 单层剖面口径与 P6c 相同（span 均值）；r_cat 用探针类标签（含 FALSE 探针行——cat token 表面类即标签，语义一致）；不重跑 patch/承载臂。
