# PREREG — COLOUR_P5AH_GLM9_KEYIDENTITY_v1 (Phase 3895)

## 目标命题（E2，可证伪）
P5ae 判 KEY-SIDE-CARRIER（diff 2.13）：asked 词位重置为裸嵌入使
asked-ratio 暴涨 17-46x，PLACEBO 无效应。但裸嵌入同时擦除「颜色词位
类别身份」与「具体 asked 身份+上下文加工」。本 phase 细化键侧排斥的
绑定对象：
- 臂 SELF：asked 词位重置为该 token 自身裸嵌入（=P5ae KEYRESET 复现锚）。
- 臂 CROSS：asked 词位重置为另一颜色 token 的裸嵌入（P5C.COLORS 中
  asked_val 的下一颜色，循环取；确定性规则）——保留「颜色词位」类别
  身份、擦除具体 asked 身份。
- H-GENERIC：排斥绑定于颜色词位类别 -> CROSS 与 SELF 等效解除排斥。
- H-IDENTITY：排斥绑定于具体 asked 身份内容 -> CROSS 明显弱于 SELF。

## 材料 / 协议
- 材料：gen_material_v2() ∩ SINGLE_ASKS（n=198，P5aa/ae 同材料）。
- 重置 blocks {2,4,6,8} 输入处；测量 L2/4/6/8 asked-ratio（P5aa/ae
  口径）；行为 flip 报告不进门。

## 冻结统计量与门
- G1 复现：r_nat4 < 0.5；|lift_SELF − lift_SELF_P5ae| <= 0.6
  （P5ae lift_KEYRESET=2.1745）。
- G2 机器：reset_effect > 0.01。
- G3 绑定判定：RATIO = lift_CROSS / lift_SELF（lift = mean ratio(L4,L8)
  差 vs NAT）。
  RATIO >= 0.50 -> KEY-CLASS-GENERIC；
  RATIO < 0.25 -> KEY-IDENTITY-SPECIFIC；
  否则 -> KEY-BINDING-MIXED。
- 逐窗剖面（L2/4/6/8 三臂 ratio）随判决落盘。

## 已知硬伤（预注册）
- CROSS 换色后「被问的是哪个颜色」的绑定关系仍未定义（裸嵌入无
  上下文，CROSS 词位既不是 asked 也不是 unasked 状态）——本 phase
  只能区分「类别身份 vs 具体身份」两个粗粒度假说，「被问标记」
  子分量仍无法直接测（与 P5ae 同源限制）。
- ratio 是 median(obs/pred)，重置后背景 kernel 变化使跨臂比较含
  系统性偏置；PLACEBO 差分（P5ae）已示非特异效应小（+0.04），
  本 phase 不再重复 PLACEBO 臂。
- 单 seed；颜色循环规则对 COLORS 表顺序敏感（预注册固定）。
