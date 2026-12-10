# COLOUR_P5V_GLM9_JOINTRESID_PREREG_v1

Phase 3882。P5s（3879）发现 joint16 与 marg10 承载同步不可分——joint 空间可能只是颜色边际的加细。本 phase 构造 **joint−marg 残差方向**（联合类质心差方向剔除颜色边际张成后正交化），直接检验「联合特异承载」。

## 一、材料与机器

- 材料：P5H.gen_twoobj(200, seed=38681)（P5s 材料 A 同 seed 复刻），问 n2，反事实 c2→cj。
- 捕获：WINDOWS=(32, 36)，(b, b+1) + 3877 自检门。
- 空间构造：V_marg = colour_space(行色 10 类)；V_joint = space_topr(joint 类, 16)；残差列 = V_joint 各列减去在 span(V_marg) 的投影，列范数 >0.1（相对单位列）者 QR 正交化 → V_jm（维数 k_jm 如实记录）。若 k_jm=0（联合空间完全落入边际张成）直接结构性判 JOINT-REDUNDANT。
- 臂：MARG（锚，P5s 预期 L36 1.000）、JOINT-RESID（V_jm）、RAND-JM（同维随机正交对照）。dose 1.0 probe-LES。

## 二、判决门（冻结，按序）

1. floor < 0.8 → **MATERIAL-WEAK**。
2. MARG max < 0.5 → **REPLICATION-FAIL**（不进账本）。
3. RAND-JM ≥ 0.5 → **RAND-CONFOUND**。
4. JOINT-RESID ≥ 0.5 → **JOINT-SPECIFIC**（联合特异承载证实：联合空间含颜色边际之外的因果有效方向）。
5. JOINT-RESID ≥ 0.1 → **JOINT-RESID-PARTIAL**。
6. 其余（含 k_jm=0）→ **JOINT-REDUNDANT**（联合承载完全可归约到颜色边际——joint16 的 1.000 是边际承载的加细视图）。

## 三、描述量（不设门）

k_jm 与各窗 cap；JOINT-RESID 的 med 剖面。

## 四、局限（预先声明）

①残差方向依赖 r=16 截断；②单 seed；③JOINT-RESID 承载也可能来自 noun 信息而非联合结构（noun9 单独不承载但与颜色交互后可能有效），本 phase 不分离。

## 五、失败动作

REPLICATION-FAIL → 查机器；JOINT-RESID-PARTIAL → 补 rand 多 seed 对照。
