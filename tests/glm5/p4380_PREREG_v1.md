# P4380 PREREG v1 — 三轴均匀剂量纯端点映射（GPU 小，闭合 P4379 MAPPING_WEAK）

## 动机
P4379 端点映射只能用 P4371 自投影臂构造，纯度不足（0.58/0.65<0.8，低剂量行保留 ks 污染）。本相位用 P4363 式均匀剂量纯推臂（Hr + s·γ·d0_med·U_src[j]，γ=8 为主、γ=4 复核）采集全部 3 轴×2 符号端点，再以纯映射重跑 P4379 中介检验。

## 装置
- 注入：Hp = Hr + s·γ·d0_med·U_src[j]；d0_med=median‖D0@U_src.T‖（锚 D0MED_REF：qwen 733.93 / gemma 12283.86，1% 容差）；γ=8 主、γ=4 复核。
- 步 1-4×轴 0-2×符号±（24 批/模型）；valid=base argmax==ks。
- 端点类 (j,s) = γ=8 臂 majority(am)；纯度门 ≥0.9（P4363 先验 1.00）。

## 主检验（纯映射重跑 P4379）
- 每行位移方向 d_i = D_inj,i @ U_src.T（λ 正标量不影响方向）；预测=端点类(argmax_j|d_j|, sign d_j)。
- 臂：fullD/wrong/samed（P4374 raw am）。
- 判决门（沿用 P4379 预注册）：fullD map_acc ≥0.8 且 ≥基线+0.15 → MEDIATED_BY_AXIS；<0.6 → OFF_AXIS_CONTENT；中间 → PARTIAL_AXIS_MEDIATION。

## 陷阱（selftest）
1. toy 均匀剂量注入行恒等（广播核对）；
2. 主导轴规则 round-trip；
3. d0_med 锚（零 GPU 部分即可跑）。
