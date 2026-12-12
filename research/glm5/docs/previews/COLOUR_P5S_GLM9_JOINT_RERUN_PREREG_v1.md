# COLOUR_P5S_GLM9_JOINT_RERUN_PREREG_v1

Phase 3879。P5j（3871）/P5k（3872）判决 invalid-by-bug（捕获循环 (b,b) 空转，「层 w 状态」实为末位词元嵌入）。本 phase 用修正捕获（forward_blocks(b, b+1)，P3m 约定 + 3877 自检门）重跑两问。

## 一、材料与机器

- 材料 A（P5j 复刻）：P5H.gen_twoobj(200, seed=38681)——问 n2，反事实 c2→cj。
- 材料 B（P5k 复刻）：P5K.gen_twoobj_n1(200, seed=38721)——问 n1，反事实 c1→c3。
- 捕获：WINDOWS=(24, 32, 36)（预/门控开/满承载三窗，时长预算内），(b, b+1) 逐块 + 自检门（跨行 std>0、||H||>5，违者 MACHINERY-FAIL）。
- 臂：marg10（colour_space，类=行色）、joint16（space_topr joint 类 r=16）、noun9（space_topr noun 类 r=9）、rand16（随机正交）；n1 材料跑 marg10+joint16。dose 1.0，probe-LES，P3m run_patch_at。

## 二、判决门（冻结，按序；主判材料 A）

1. floor < 0.8 → **MATERIAL-WEAK**。
2. rand16 ≥ 0.5 → **RAND-CONFOUND**。
3. marg10 max < 0.5 → **REPLICATION-FAIL**（P5q 已证同族材料颜色边际承载；失败=机器/材料异常，不进账本）。
4. noun9 ≥ 0.5 → **NOUN-CARRIER**（名词类空间承载，超预期）。
5. joint16 ≥ 0.5 且 noun9 < 0.1 → **JOINT-CARRIER-CONFIRMED**（P5j「联合不承载」翻案：联合类承载）。
6. joint16 ≥ 0.5 且 noun9 ≥ 0.1 → **JOINT-NOUN-MIXED**。
7. joint16 < 0.1 → **JOINT-ABSENT-CORROBORATED**（修正机器下联合类仍不承载，P5j 结论升格稳固事实）。
8. 其余 → **JOINT-WEAK**。

## 三、材料 B 描述判（不设门，如实并列）

n1 材料 marg10 flip 剖面：≥0.5 记 N1-CARRIER、<0.1 记 N1-ABSENT——「承载按被问对象组织」问题的修正机器答案。

## 四、局限（预先声明）

①三窗截断（原七窗）：onset 精度降低，若 JOINT-WEAK 需补窗；②单 seed 材料；③joint16 含颜色边际信息近似，joint 与 marg 的承载差才是结构信息，报告并排 cap 值辅助解释。

## 五、失败动作

MACHINERY-FAIL/REPLICATION-FAIL → 修机器重跑；JOINT-WEAK → 补 L28/L20 窗。
