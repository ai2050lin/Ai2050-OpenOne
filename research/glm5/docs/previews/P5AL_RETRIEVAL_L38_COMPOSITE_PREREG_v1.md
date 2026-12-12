# P5AL_RETRIEVAL_L38_COMPOSITE_PREREG_v1 (Phase 3905)

日期：2026-12-10 05:14 | 模型：GLM4-9B 本地快照 | 种子=材料 seed 38681（与 P5q/P5aj 逐位同材料）
查重回执：MEMO 中 P5x（3884）复合 patch 仅在算术域执行；检索域 L38 复合 patch 无先例（P5q 3877 只做单窗扫描）。本轮为 P5x 协议跨域迁移首跑。

## 研究问题

算术域判定「L37-38 重组必需」（L38-CONFLICT：L36+L38 复合 patch 跌至 A38 水平）。检索域承载窗延伸到 L38（P5q 锚 L36=1.000、L38=0.925，margin L38 仍 3.24）——检索域在 L38 重新施加子空间增量是否同样冲突？即「存储构型→读出构型旋转」是否跨域普适，还是检索域读出可直接使用存储形式？

## 方法

材料：P5H.gen_twoobj(n=200, seed=38681)（与 P5q 逐位同材料）；patch 机器 = P5q full_scan_v2 口径（逐窗源捕获约定）：D_w = V_w 投影(源态 Hsrc_w[pd.si] − 目标态 Hn[w][pd.i])，注入 = 末位置换为 Hn[w]+D_w。臂（P5X.run_arms 多窗机器）：
- A36（仅 L36）；A37（仅 L37）；A38（仅 L38）；ACOM（L36+L38）；ARAND（L36 幅度匹配随机方向）。
- E1 动力学：A36 臂捕获 L37/38/39 末位状态，计算 patch 诱导位移范数与 V36 子空间份额（P5x 口径）。
- flip = cids 限制 argmax == cj。

## 判决门（预注册，门序同 P5x）

floor < 0.8 → REPLICATION-DRIFT；A36 flip < 0.6 → REPLICATION-DRIFT；ARAND > 0.10 → MACHINERY-FAIL；ACOM ≥ A36 − 0.05 → TRANSITION-BYPASS（检索域与算术域分歧：L38 重施加无冲突）；ACOM ≤ A38 + 0.05 → L38-CONFLICT（旋转跨域）；其间 → PARTIAL-BYPASS。

## 通过/失败动作

通过：MEMO Phase 3905；BYPASS 与 CONFLICT 都进入综合 v6.5 的域差异条目（相变点位置/旋转必要性按域分化）。失败（DRIFT/FAIL）：修机器或换锚后重新预注册。

## 风险与硬伤（预登记）

A36/A38 门限重叠带（0.95-0.975）由门序消解；单 seed；ACOM 的 L38 patch 用自然 H38 锚（非 patched 轨迹源，与 P5x 同一限定）；检索域 margin 峰在 L33（P5aj），L37-38 是否为检索域相变点未知——若相变点前移，L38 复合的判决解释需按实际相变位置限定。
