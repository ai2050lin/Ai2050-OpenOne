# P4382 PREREG v1 — 预测③ wrong 臂子轴分层检验（零 GPU）

## 动机
P4381 条款⑧′+预测③：qwen wrong-donor 改写主要由轴位移通道引导（命中 0.926）。若通道定位正确，**注入 delta 主导轴落在确定性端点上的行**（P4380 纯度 ≥0.9）改写率应显著高于落在非确定性子轴上的行。

## 数据（全冻结，零 GPU）
- P4374 raw：wrong/samed/fullD c1 am + wrong/samed 行映射（`wrong`/`samed` 数组）；ks/kd（P4340 raw）。
- P4338 states：D=Hd−Hr（每步 156 行）。
- P4380 report purity：qwen 纯端点={(0,+),(0,−),(1,+),(1,−)}，非确定={(2,+),(2,−)}；gemma 纯={(0,−),(1,±),(2,±)}，非确定={(0,+)}。

## 检验
- 每行注入 delta 方向 d=D[jmap]@U_src.T；主导端点 (j*,s*)；分层=确定组 vs 非确定组。
- 指标：donor_kd 率 = P(am == kd[jmap])（P4374 口径）；附 own_kd。
- 门：gap = donor_kd|确定 − donor_kd|非确定 ≥ 0.15 → **PRED3_CONFIRMED**；<0.15 → PRED3_FAIL（qwen）；gemma 非确定组仅一个端点、检验力有限，登记性报告不设门。
- 每步全表落盘（REPORT_STANDARD §2）。

## 陷阱（selftest）
1. toy 分组 donor_kd 手算；
2. 端点键 int/str 一致（P4379 教训）；
3. jmap 重排与 kd[jmap] 对齐。
