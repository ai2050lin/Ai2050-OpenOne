# PREREG — COLOUR_P5AE_GLM9_KEYSIDE_v1 (Phase 3891)

## 目标命题（E2，可证伪）
P5aa 判 MIXED-STATE：答案位（query 侧）重置使 asked-ratio 部分回升
（L4 11x、L6 2.1x）但仍远低于核水平——残余分量假说为键侧/结构性排斥。
本 phase 对称干预键侧：把 asked 词位（被问属性值 token）位置的残差态
在 blocks {2,4,6,8} 输入处重置为裸词嵌入。该位置的 K/V 及其输出 V
全部改变；答案位（末 token）自身状态未动。
- H-KEY：asked 词位表示携带排斥信息并经键侧作用于读出 ->
  重置后 asked-ratio 显著回升（超出非特异效应）。
- H-NULL：键侧无独立承载（残余分量为结构性/头级固有）-> 不回升。

## 材料 / 模型 / 协议
- 材料：gen_material_v2() 中 ask in SINGLE_ASKS（P5aa 同材料，n=198）。
- 干预臂：
  - NAT：无干预（复现锚 P5o L4 ratio 0.019）。
  - KEYRESET：asked span 全部 token 位置（P5O.VAL_KEY[ask_attr] 对应
    token 索引，右对齐坐标）@ blocks {2,4,6,8} 输入重置为该位置裸嵌入。
  - PLACEBO：非 asked 的 ground 属性 span（asked=color 用 ground_size，
    否则 ground_color）同剂量同块重置——控制「擦任意词位」的非特异效应。
- 测量：MEAS_BLOCKS L2/4/6/8 asked-ratio（P5O.asked_ratio，P5aa 口径，
  重置块覆盖全部测量块 -> fresh query 读出）；行为 answer flip。

## 冻结统计量
r_nat4 = NAT L4 ratio；
lift_X = mean(ratio_X(L4, L8)) - mean(ratio_NAT(L4, L8))，X in
{KEYRESET, PLACEBO}；diff = lift_KEYRESET - lift_PLACEBO；
reset_effect = max_i max_b |P_reset[i,b] - P_nat[i,b]|（注意概率矩阵
须有变化，机器门）。

## 门（冻结）
- G1 复现：r_nat4 < 0.5，否则 REPLICATION-DRIFT。
- G2 机器：reset_effect > 0.01，否则 MACHINERY-FAIL。
- G3 特异键侧：diff >= 0.30 -> KEY-SIDE-CARRIER；
  diff < 0.10 -> KEY-SIDE-NEGATIVE；否则 KEY-MIXED。
- 附加报告（不进门）：raw lift_KEYRESET / lift_PLACEBO、各臂行为 flip
  （KEYRESET 擦身份，行为可能变化，如实登记不作为门）。

## 已知硬伤（预注册）
- 裸嵌入重置擦除 asked 词位的全部上下文加工（含颜色身份本身）——
  若模型靠身份内容排斥，此设计无法区分「排斥信息被擦」与「词位本身
  被擦」；PLACEBO 差分只控制非特异注意扰动，不控制身份擦除。
  故本 phase 只能判定「词位表示整体（含身份）是否经键侧承载排斥」，
  不能细化到「被问标记」子分量。
- 单 seed；ratio kernel 窗口 +/-2 依赖非 span 背景，重置会改变背景。
- spans_for_row 依赖模板结构（parts[4..6]），材料变化需重新校验。

## 失败动作
门失败 -> 判决不进账本；行为崩（flip_KEYRESET < 0.5）如实登记为
解释限制，不触发门（不进账本的判决除外）。
