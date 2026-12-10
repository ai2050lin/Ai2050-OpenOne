# ARITH_P5W_GLM9_L38DIP_PREREG_v1

Phase 3883。P5t（3880）ones 承载 L36 0.875 → L38 0.435 回落的机制解剖。两个候选：**读出交棒**（L38 答案已在读出流中成形，patch 与之冲突）vs **子空间失稳**（L38 类均值子空间本身散开，cap 下降）。

## 一、材料与机器

- 材料：P5G.gen_add_fewshot(200, seed=38671)（P5t 同款，cj=ci+1 反事实，ones 因子）。
- 捕获：WINDOWS=(32, 34, 36, 37, 38)（末端加密），(b, b+1) + 3877 自检门。
- E2：ones flip + cap 五窗剖面（dose 1.0 probe-LES）。
- E1 logit lens：各窗 H_w 经 decoder.norm+lm_head 取 100-token 表内 logits——报告 median margin（lg[ci]−lg[cj]）与 top1==ci 占比。

## 二、判决门（冻结，按序）

1. floor < 0.8 → **MATERIAL-WEAK**；自检未过 → **MACHINERY-FAIL**。
2. flip(L36) − flip(L38) < 0.05 → **HANDOFF-ABSENT**（回落不成立于本材料——P5t L38 观察不复现，如实报告）。
3. drop ≥ 0.2 且 cap38/cap36 ≥ 0.8 且 lens 上升（margin_L38 ≥ margin_L36）→ **HANDOFF-SUPPORTED**（读出交棒：子空间仍在而读出已交棒，patch 冲突成形 logits）。
4. drop ≥ 0.2 且 cap38/cap36 < 0.8 → **SUBSPACE-UNSTABLE**（子空间失稳：类均值几何本身散开）。
5. 其余 → **DIP-MIXED**（如实并列成分）。

## 三、描述量（不设门）

五窗 flip/cap/margin/top1 全剖面；34/37 突变定位。

## 四、局限（预先声明）

①单任务单 seed；②lens margin 只取 ci−cj 对，不排除其他 token 竞争；③patch 冲突假说未做「L36 patch + L38 放行」双窗复合干预（留待下轮）。

## 五、失败动作

DIP-MIXED → 双窗复合干预实验设计；HANDOFF-ABSENT → 查 seed 与捕获一致性。
