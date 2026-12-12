# COLOUR_P5Q_GLM9_CARRIER_RERUN_PREREG_v1

Phase 3877. Freeze: 2026-12-09. E2, GPU（GLM-9B，串行）。

## 一、机器缺陷审计（本阶段的审计结论）

`forward_blocks(model, xb, ang, mask, b0, b1)` 语义为 `for b in range(b0, b1)`（半开区间）。以下脚本捕获层状态时误写 `(b, b)` → **空转**，所谓「层 w 末位状态」实为**词元嵌入**（末位 token 在模板族内相同 → 跨行逐位相同 → std=0）：

| 脚本 | 位置 | 受损内容 | 状态 |
| --- | --- | --- | --- |
| arith_p5f (3866) | :125 forward_win_capture | 加法域九窗 E2 patch 全部；E1 jump_point 待查 | 勘误待复验 |
| arith_p5g (3867) | :132 full_scan | 加法域 band scan | 勘误待复验 |
| arith_p5h (3869) | :105 full_scan | 两对象七窗 E2 全部（0.095 为嵌入注入伪影） | 本阶段重跑 |
| arith_p5j (3871) | :89 capture_windows | 联合/边际/名词/随机四臂全部 | 勘误待复验 |
| arith_p5k (3872) | 继承 P5H.full_scan | n1/n2 对比全部 | 勘误待复验 |
| arith_p5m (3874) | 继承 P5H.full_scan | 三臂全部（判决无效） | 本阶段重跑 |
| arith_p5n (3875) | :65,:70 capture_both | 未 launch，smoke 拦截 | 已修复（freeze2） |

未受损（(0,b)/(b,b+1) 正确）：P3m run_full_capture、P5a/P5b/P5d（P5B 机器）、P5e/P5i、P5c/P5l 注意力捕获、P5o。全部行为地板（P5g few-shot、P5h/m floor）未受损。

**根因教训**：半开区间 API 用 `(b, b)` 当「处理第 b 块」用——正确写法 `(b, b+1)` 逐块或 `(0, b)` 一次到位；且捕获必须带跨行 std>0 自检（嵌入捕获 std 恰为 0，确定性判别器）。

## 二、重跑协议（= P5h/P5m 协议逐字，仅修复捕获）

材料逐位不变：臂 A = P5H.gen_twoobj(200, seed=38681)（P5h 材料）、臂 B/C = P5M.rows_b/rows_c(200, seed=38681)。每臂 floor（门 0.8）→ **修正版 full_scan**（捕获 = 逐块 forward_blocks(b, b+1) 后的末位状态；colour_space 类质心 SVD；src 差投影 dose 1.0 patch）→ flip/med 剖面。WINDOWS=(16,20,24,28,32,36,38)，N=200/臂。

机器自检门（新增，每窗）：跨行 std max > 0 且 ||Hw|| 均值 > 5，否则 MACHINERY-FAIL。

## 三、判决门（冻结，沿用 P5m 树）

1. 任一臂 floor < 0.8 → MATERIAL-WEAK。
2. maxA ≥ 0.1 → CARRIER-DRIFT（P5h 修正后仍 ≥0.1 但与伪影 0.095 不同源，如实并列）。
3. maxB ≥ 0.5 且 maxC ≥ 0.1 → COMPETITION-KEY。
4. maxB ≥ 0.1 且 maxC ≥ 0.1 → COMPETITION-PARTIAL。
5. maxC ≥ 0.1 且 maxB < 0.1 → BINDING-KEY。
6. maxB ≥ 0.5 且 maxC < 0.1 → ANOMALY-B-ONLY。
7. 其余 → CARRY-ABSENT-GENERAL（修正机器下仍失败——此时否定结论才真正成立）。

**判读规则**：修正后若 maxA ≥ 0.5，则 P5h/P5j/P5k/P5m 的「两对象承载失败」结论整体翻转为 CARRIER-PRESENT（来源-组织对应律回到 +1 轨道），原四条 E2 记录全部标记 invalid-by-bug；若仍 < 0.1，失败结论升级为机器修正后的稳固事实。
