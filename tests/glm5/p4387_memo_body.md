## 预注册
p4387_PREREG_v1.md（sha256 df554b2d...a3cbd91）。装置核验：读出态级注入顺序可交换，「先推后叠」改述为**共现竞争**（外加均匀方向端点 vs 注入内容身份同时在场，落点归属）。5 臂 × 4 步 × 156 行（pushP/pushM/delta_only/sumP/sumM × γ∈{8 主,4 复核}），推臂=gemma 轴 1 ±（P4380 端点纯度 1.0 冻结引用：ax1+→类 1 动物、ax1−→类 0 水果）、D0MED_REF=12283.86。非歧义掩码（dc≠端点类）进门。

## 结果（判决按预注册机械映射）
- **gemma `DIRECTION_DOMINATES`（g4_stable=True）**：γ=8 sum 臂落点几乎完全归外加方向——sumP dirwin=**0.9815**/conwin=0.0144（n=486）、sumM dirwin=**1.0**/conwin=0.0（n=399）；γ=4 同类别。**内容身份写入被外加方向完全压制**：delta_only donor_hit 0.551（P4374 锚）在 sum 臂塌到 ≤1.4%——内容 delta 单独有效、共现失效。
- **qwen（探索性登记非门）`SIGN_SPLIT_DIRECTION_DOMINATES_VS_CONTESTED_MIXED`（g4_stable=False）**：sumP（端点家电）dirwin 0.606/conwin 0.390 勉强方向主导、sumM（端点动物）dirwin 0.543/conwin 0.309 竞争混合；sum 臂端点纯度 0.80/0.62 vs push 臂 1.0/1.0=内容 delta 显著稀释方向确定性。**跨模型反差**：gemma 方向压制内容（0.98-1.0 vs ≤1.4%），qwen 内容与方向竞争（0.55-0.61 vs 0.31-0.39）——与「两种方向」条款⑧″互补：gemma 两方向是不同对象且外加方向优先级更高；qwen 两通道强度可比、竞争分符号。
- 范数记账：gemma push 分量 98271 vs delta 中位 22512（4.4×）；qwen 5871 vs 2942（2.0×）——方向主导伴随范数优势，共现竞争非等范数设计（登记为解释限定）。

## 锚（全过）
A1 pushP/pushM γ=8 与 P4380 raw 位级 dev=0（双模型）；A2 delta_only 与 P4374 raw 位级 dev=0（双模型）；A3 d0_med 相对偏差 0/6e-6。

## 判决引用规则
qwen sum 臂读数为探索性（门只在 gemma 主侧），引用须带「探索性」标记；范数非等设计限定随行。

## 教训
dc 全表 vs 池化表广播维度（156 vs 624）两处同类错误——行级材料复制到步池化时先构造显式 tiled 数组（dc4/amb4），禁止原地混用两套索引。
