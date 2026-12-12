# P6C_ISA_EXPANDED_PREREG_v1 (Phase 3907)

日期：2026-12-10 05:43 | 模型：GLM4-9B 本地快照 | 种子 39051
查重回执：P6a（3900）/P6b（3903）为 is-a 树几何仅有的现役记录；扩容材料（4 L2 组×4 L1 类×4 实体）无先例。本轮 = P6b 预注册的失败动作「材料扩容定案」的执行。

## 研究问题

P6b 的树几何信号（θ_min 与 within−cross 居离散零分布上沿 rank 1/10、p=0.102，组间平面 85.7° vs null5 56.9° 强分离、组内平面干净 rank-2）在 6 类小材料下功效不足。扩容到 **4 L2 组×4 L1 类×4 实体=64 实体**后置换零分布支撑点从 10 升到 ~6300 万（16 类分 4 组），树几何能否定案（TREE-ROBUST）？早窗承载（P6b EARLY-CARRIER-CONTENT）是否随材料扩容复现？

## 材料

4 组跨域知识集（跨域检验）：动物（鸟/鱼/昆虫/哺乳动物）、交通工具（汽车/船/飞机/火车）、食物（水果/蔬菜/饮料/主食）、家具（桌子/椅子/床/柜子），每类 4 实体（封闭列举于脚本）。探针/实体：TRUE_L1、TRUE_L2、FALSE_SIB×3、FALSE_CROSS×12 = 17 探针；n=64×17=1088 行。few-shot 前缀沿用 P6a 格式（演示实体与测试集不相交）。

## 方法

P6b 全套口径：CHECK_LAYERS=range(2,40,2) 捕获（实体 span/类别 span/答案位）；l*=r_scan argmax（未舍入、并列偏大层）；θ_min 秩截断口径（P6b 修正版）；θ_min 与 within−cross 差的 class→group 标签置换零分布 N=20000；4 个组内对比平面（SVD top-3）两两主角度 + 置换零分布；平面奇异谱（有效秩）+ unembedding 投影；patch：L4 锚定（s∈{1,2,4,8}×‖D_true‖ 的 rand 起翻，s*=首个 flip≥0.10）三臂 TRUE/WRONG(错配第三类质心)/RAND(同幅度)。

## 判决门（预注册）

- 地板（各 ptype 正确率）min < 0.85 → FLOOR-WEAK 不进账本。
- 捕获自检（跨行 std>0、范数分层门）失败 → MACHINERY-FAIL。
- 树几何定案：θ_obs ≥ θ_null95 + 5° 且 diff_obs > diff_null95 + 0.05 → **TREE-ROBUST**；否则 TREE-NULL。
- 平面共享：组间平面最小主角度 ≤ null5 → SHARED-PLANE；否则 PLANES-DISTINCT。
- 早窗承载：TRUE ≥ 0.30 且 TRUE−WRONG ≥ 0.15 且 TRUE−RAND ≥ 0.15 → EARLY-CARRIER-CONTENT；否则 EARLY-SCALE-ONLY。
- 复合判决 = TREE-*|PLANE-*|EARLY-*。

## 通过/失败动作

通过：树几何定案（ROBUST+DISTINCT）写入综合 v6.5 修订（层级子空间分解升正式候选）；FLOOR-WEAK 则替换不可靠类别重跑（材料可更换范围预注册于此：各类别可换为同组常见类，实体可换同级常识实体）。

## 风险与硬伤（预登记）

地板风险最大（64 实体的常识可靠性）；材料仅单 seed 单措辞模板（「X是一种Y吗」）；组间平面两两角度共 6 对，多重比较未校正（报告全部 6 对）；置换零分布 N=20000 在 6300 万支撑点下仍欠采样（p 值下限 ~5e-5，足够定案）；patch 仅早窗单窗。
