# P4354 PREREG v1 — 编码-行为分离读出侧定位

## 查重
P4338/P4340/P4342 检验行为面 flip；P4350/P4351 检验编码面 MI。「编码存活但行为崩」的中间段（logits 转化、top1 竞争、注入转化率）无先例。无重复。

## 冻结输入
- `p4338_gen_rule2/states_{model}_step{si}.npz`（Hr/Hd，全 5 步）
- U_F3（P4322）+ U_src（P19）；gemma 载体轴=U_F3 轴 1（P4351 冻结）、qwen=U_F3 轴 0/2
- P4338 自然臂 raw（flip_src_nat 等作复现锚，dev<1e-2）

## 假设与分段
编码→行为链三段：
- S1 编码→logits：类词 logits 在三 kd 组间的分离度（KW on class-logit margins，零 GPU）与 unembedding 类词行 × 载体轴余弦（读出几何）
- S2 logits→argmax：top1 竞争（top1-类词 gap 分布；top1 解码类别）
- S3 注入→行为：冻结态上沿载体轴注入匹配剂量 ± 符号（P4340 协议），测类词 logits 变化（转化率）与 flip

## 门与判决
- 预检：P4338 五步自然臂位级复现 dev<1e-2；step0 类词 logits margin 复现 P4319 口径。
- G-S1：step3 类词 margin 三组 KW p<0.05（零 GPU）→编码已到 logits 段
- G-S3a：注入后类词 margin 变化 |Δ|≥自然臂同轴效应的 30% →读出转化存活
- G-S3b：注入 flip≥0.30 →行为可转向
- 判决（gemma 为主对象、qwen 对照）：
  - S1 PASS+S3a PASS+S3b FAIL → **READOUT_COMPETITION**（logits 有信息但 top1 竞争压制）
  - S1 PASS+S3a FAIL → **UNEMB_DECODING_LOSS**（unembedding 不再读该子空间）
  - S1 FAIL → **CODE_NOT_IN_LOGITS**（编码未到 logits 段）
- 白名单约束注记：P4338 flip 口径为 4 类词白名单内 argmax；全词表 top1 分开报告。

## 严格审视预登记
1. gemma 生成退化（列举循环）可能使 step3 类词 logits 整体压低——top1 gap 中位数与 step0 对照并行报告。
2. 注入臂剂量用 P4340 逐行匹配协议（λ=d0/ds），ds 取载体轴投影范数。
3. 符号翻转臂（−系数）并行：P4347 教训（方向性主张必须 ± 双符号）。
4. qwen 平行全段对照，防止「gemma 特有」误判。

## 预算
零 GPU 段+S3 段 <8 min GPU（156 行 × 6 臂 × 2 模型，<10GB 显存）。
