# P4399 PREREG v1 — SUM γ=1 DOSE POINT（GPU 极小，装置逐字复用 P4395/P4387）

## 目标

γ=1 补点定位内容写入阈值下界。现役剂量面（P4395/P4387）：
dc0 内容赢率 win 单调 g8 0.3750 < g4 0.5865 < g2 0.6635（γ↓ 内容↑）；
聚合逃逸率 esc 非单调 g4 峰 0.3686（竞争窗口），g2 0.3349 谷侧；
sumP dirwin 单调 0.5801(g2) < 0.6843(g4) < 0.8029(g8)；
pushM 端点率 0.8526(g2) < 0.9712(g4) < 1.0(g8)。
γ=1 预测：内容赢率继续上升（阈值在 γ<1 或 γ≤1 平台），逃逸率低于 γ=4 峰。

## 装置

- import P87.load_core / P19.cls_logits_batch / D0MED_REF 逐字复用（P4395 同款）
- 四臂 pushP/pushM/sumP/sumM @ g1，step1-4，qwen，156 行
- dc 口径 = kd[wrong]

## 主门

- **G_CONTENT_LOWER**：win_g1 > win_g2 = 0.6635（冻结 g2 round4）
  → 内容写入阈值下界 < γ=1；过门判决 DOSE_THRESHOLD_LOWER_BOUND
- **G_ESC_VALESIDE**：esc_g1 < esc_g4 = 0.3686（γ=4 峰谷侧延伸）
- 败分支：G_CONTENT_LOWER 败（win_g1 ≤ 0.6635）→ CONTENT_PLATEAU_G1
  （内容赢率 γ≤2 平台，阈值定位在 γ=2 之上方读法）

## Support 表（registered，无门）

- G_DIRP_DOSE：dirp_g1 < 0.5801（方向纯度剂量单调低剂量延伸）
- G_PUSH_ANCH：pushM_g1 端点率（预期 < 0.8526）
- steps_table 逐步全表（纪律：report 必须含逐步全表）

## 锚

- A1：冻结复算 dev——P4395 REF 全部键（esc_g8/esc_g4/win_g4/dirp_g4/dirp_g8/
  pushM_g8/pushM_g4）+ 新增 g2 冻结值 esc_g2=0.3349/win_g2=0.6635/dirp_g2=0.5801/
  pushM_g2=0.8526，全部 round4 容差 5e-5
- A2：g1 采集后 pushM_g1_am 形状 (4,156) 且取值 ⊂ {0,1,2}

## 禁止事项

- 禁机制级「阈值」引用（P4396 纪律）：即使 G_CONTENT_LOWER 过门，结论措辞为
  「阈值下界 < γ=1」的描述性定位，非真实阈值主张
- 禁 ks[wrong]；S 表禁升级主结论
