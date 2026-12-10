# P6B_ISA_TREE_QUANT_PREREG_v1 (Phase 3903)

日期：2026-12-10 04:12 | 模型：GLM4-9B 本地快照（40 块）| 种子 39031
查重回执：MEMO（glm5）全文检索 is-a / 树几何 / within_cs——仅 P6a（3900）一条现役记录与 P6b 设计草案（3900 条目内，未执行）；无同类已运行测试，本轮为首次执行。

## 研究问题

- Q1（树几何定量化）：P6a 的两层树几何信号（θ_min=83.2°、within_cs=0.498 vs cross_cs=0.039）是否经得起 label-shuffle 零分布检验？两组的组内对比平面是否为低秩、跨组是否共享（平面-平面主角度）、平面内容（unembedding 投影）是什么？
- Q2（承载与修复定位）：早期窗（L4-8）注入的类别方向在何处被修复（P6a：L4 flip 1.000→L16+ 0.083）？晚期重注入能否恢复行为（修复=持续监督 vs 一次锁定）？晚期窗在幅度校准（rand 起翻锚定）后是否出现内容特异承载（TRUE vs 错配第三类质心 vs 随机方向）？

## 方法

- 材料：P6a 原样（2 L2 组×3 L1 类×3 实体=18 实体、9 探针/实体、n=162、few-shot 前缀），复用 build_rows/spans/cat_spans。
- 捕获：CHECK_LAYERS=range(2,40,2)，实体 span/类别 span/答案位；全场捕获状态落盘 npz（采一次多次分析）。
- 几何块（零额外前向）：l*=r_scan argmax；父轴 u、组内对比矩阵 Sw、θ_min；θ_min/within−cross 差均带 N_PERM=2000 次 class→group 标签置换零分布；两组组内平面（SVD top-2）平面-平面主角度带置换零分布；平面奇异谱（有效秩）与 unembedding 投影 top-token；父轴投影对照。
- patch 块：目标=FALSE_SIB 36 行。每窗 w∈{4,8,32,36,38}：D_true=V_w 投影(真类质心−h_cat)；D_wrong=V_w 投影(错配第三类质心−h_cat)（第三类=跨组且非被探类，确定性选取）；RAND=逐行同范数随机方向。幅度锚定：逐窗扫描 s∈{1,2,4,8,16}×‖D_true‖ 的随机方向注入，s*=首个 mean flip≥0.10 的尺度；三臂在 s* 下判决。
- 修复图：L4 自然尺度单段（基线）；{L4+w2} w2∈{8,12,16,20} 自然尺度重注入；{L4+L36 锚定尺度} 晚期重注入组合。

## 判决门（预注册）

- G1 树几何：θ_min_obs ≥ θ_min_null95 + 5°，且 (within−cross)_obs > (within−cross)_null95 + 0.05 → TREE-ROBUST；否则 TREE-NULL。
- G2 平面共享：观测组间平面最小主角度 ≤ 置换零分布 5% 分位 → SHARED-PLANE；否则 PLANES-DISTINCT。
- G3 承载：flip_TRUE ≥ 0.30 且 TRUE−WRONG ≥ 0.15 且 TRUE−RAND ≥ 0.15 → CARRIER-CONTENT；TRUE<0.30 → SCALE-ONLY（含 TRUE≈WRONG≈RAND 的幅度通道情形）。
- G4 修复：L4+L36 组合 flip ≥ 0.5 → REPAIR-REWRITABLE-LATE；< 0.5 → REPAIR-LOCKED-LATE（晚期锁定，与 P6a 一致则确认）。
- 地板 <0.85 → FLOOR-WEAK 不进账本；捕获自检（跨行 std>0、范数分层门）失败 → MACHINERY-FAIL 不进账本。

## 通过/失败动作

通过：结果与复合判决写入 MEMO Phase 3903；树几何若 ROBUST+SHARED-PLANE，升级为「层级子空间分解」正式候选，下一 Phase 做跨域扩容（任务⑤）。失败：按门限述限定命题，保留观察，列出替代解释（如平面秩不足、置换零分布过松）。

## 风险与硬伤（预登记）

单 seed、6 类小集合（平面秩≤2，主角度统计功效有限）；锚定用随机方向起翻作为幅度单位假设「随机方向效应≈纯幅度通道」，若随机方向在晚期窗结构性无效（florr 永不过门）则以最大尺度记 s* 并标注；flip 贴零带跨 run ±0.05 抖动（门取 0.15 余量覆盖）。
