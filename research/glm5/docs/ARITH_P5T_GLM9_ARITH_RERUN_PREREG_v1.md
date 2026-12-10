# ARITH_P5T_GLM9_ARITH_RERUN_PREREG_v1

Phase 3880。P5g（3868）/P5f（3866）E2 判决 invalid-by-bug（捕获 (b,b) 空转 → 末位词元嵌入）。本 phase 用修正捕获重跑 P5g few-shot 加法双因子承载扫描，对「加法域无承载/无层带跃升」（BAND-ABSENT）做终审。P5f 的 E1 jump 剖面（P5B 机器）不受损，不需复验。

## 一、材料与机器

- 材料：P5G.gen_add_fewshot(200, seed=38671)（4 示范对 few-shot 前缀，两位数加法）；digit_token_table 按 value 索引；behavioural_floor（few-shot 通道，历史 4/4）。
- 捕获：WINDOWS=(16,20,24,28,32,36,38) 全七窗（层带跃升问题是本判核心，不裁窗），(b, b+1) 逐块 + 3877 自检门。
- 臂：ones（个位类 colour_space）、tens（十位类）双因子，dose 1.0 probe-LES，P3m run_patch_at；报告 flip/med。

## 二、判决门（冻结，按序）

1. floor < 0.8 → **MATERIAL-WEAK**。
2. 捕获自检未过 → **MACHINERY-FAIL**。
3. 任一因子任一窗 flip ≥ 0.5 → **ARITH-CARRIER-PRESENT**（加法域存在承载：BAND-ABSENT 翻案，「层带=任务结构依赖」主张受挫，承载窗与 onset 剖面如实报告）。
4. 全部 flip < 0.1 → **ARITH-CARRIER-ABSENT-CORROBORATED**（修正机器下加法域仍无承载，P5f/P5g 结论升格稳固事实——来源-组织对应律的计算型分支成立）。
5. 其余 → **ARITH-CARRIER-WEAK**（部分承载，如实并列 onset 与因子差）。

## 三、局限（预先声明）

①单 seed、单任务（两位加法）；②值子空间 patch 只检验「类均值子空间承载」，不排除其他编码形式（如顺序/进位电路）；③GLM-9B few-shot 加法是「模式补全」而非原生算术，结论限定此通道。

## 四、失败动作

MACHINERY-FAIL → 修机器重跑；ARITH-CARRIER-WEAK → 补 rand 对照臂与窗加密。
