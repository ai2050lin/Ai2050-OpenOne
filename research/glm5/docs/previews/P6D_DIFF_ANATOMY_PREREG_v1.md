# P6d（3908）预注册：diff-margin 解剖——组合学对比子空间基线 vs 真实共享子轴信号

## 查重回执
P6a（3900）/P6b（3903）/P6c（3907）为 is-a 树几何线现役记录；diff 边缘解剖无先例。本轮 = P6c next ①② 的执行，材料/捕获零前向（native_states.npz 离线复用）。

## 背景与假设
P6c：diff=0.3708 显著（p=0.0094）但 margin +0.0238<0.05 冻结门 → 合取判 TREE-NULL。cs_stats 口径为兄弟对比向量（类均值两两之差、单位化）的 |cos|：within=同组对比对、cross=跨组对比对（p6b 实现仅用 groups[0]×[1]，置换下无偏但方差大；本轮用全 216 对复核）。

**主假设 H-BASE**：每组 4 类的 6 条对比向量天然共处 rank≤3 子空间，within |cos| 被组合学约束抬高（纯噪声 4 元组的对比对 |cos| 基线 ~E|cos(dim 3)|≈0.3-0.4）。置换零分布的 diff_null95≈0.347 即该基线，真实树结构信号 = obs_within − null_within 中位数，量级可能只有 ~0.05-0.08 → diff margin 偏边缘是**门的口径问题**而非结构缺失。

## 分析（全部离线，无前向）
1. **基线分离**：
   - 纯噪声合成：d=4096 中随机 4 元组 → 6 对比 → within |cos| 分布（N=20000 组）；验证 H-BASE 量级。
   - 真实数据置换零分布重生成（N=20000，同一 rng 种子约定 39081），分别保存 within-null / cross-null / theta-null 数组（P6c 只存了百分位）。
2. **双侧归因**：obs_within=0.4289 vs null_within 分布；obs_cross=0.0581 vs null_cross 分布 → 判定边缘性来自 within 侧（共享子轴弱）还是 cross 侧（跨组泄漏强）。p_within=(null_w≥obs_w)、p_cross=(null_c≥obs_c)。
3. **分量分解**（组内共享子轴 vs 类特异残差）：每组 v_g = 6 条对比的 PC1（组内共享子轴）。对比向量分解 d = (d·v_g)v_g + r：
   - within_full=0.4289（复现）、within_resid（残差对 |cos|）→ 若降至组合学基线，组内对齐全部由 v_g 承载；
   - v_g 一致性：同组对比对 signed cos 中位数（共享轴是否单向）；
   - 跨组子轴泄漏：|cos(v_g, v_h)| 6 组对分布 vs 4096 维噪声基线 sqrt(2/(π d))≈0.0125；cross_full=0.0581 的来源（子轴泄漏 vs 残差噪声）。
4. **θ 口径复核**：theta-null 分布形状与 obs_theta=69.52 的位置（P6c p=0.00495 复现）。

## 判决门（预注册）
- BASE-CONFIRMED：噪声合成 within 基线 ≥0.30 且 null_within 中位数 ≥0.30 且 (obs_within − null_within_med) < 0.10 → 边缘性归因组合学基线；
- SIGNAL-WEAK-WITHIN：obs_within 低于 null_within95（p_within>0.05）→ 组内共享子轴信号弱；
- CROSS-LEAK：obs_cross > null_cross95（p_cross<0.05）→ 跨组泄漏；
- 归因输出按主因排序（BASE / WITHIN / CROSS 可组合）。

## 为任务③（门修订）输出
若 BASE-CONFIRMED：候选门修订 = diff 门改为 **within 单侧判据**（obs_within > null_within95，置换零分布已内含组合学基线）或 standardized margin（(obs−null_med)/null_std ≥ 3）。正式修订另起 Phase 预注册后单点重判（复用本轮 null 数组）。

## 边界
- 仅 C0（l*=38 层类质心）单层；层依赖不查。cs_stats 全对比对口径（216 对）与 P6c 冻结口径（36 对）的差异将单独报告，重判统一用冻结口径避免口径漂移。
