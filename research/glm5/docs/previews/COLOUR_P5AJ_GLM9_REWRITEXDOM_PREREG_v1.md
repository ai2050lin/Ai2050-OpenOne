# PREREG — COLOUR_P5AJ_GLM9_REWRITEXDOM_v1 (Phase 3898)

## 目标命题（E2，可证伪）
P5ab/P5af（算术域）证明下游对答案方向持续监督重写：L29 注入 u_cj
被修复（flip 0.005）、R30-33 重注入全被修复、margin 过零 L32→33。
本 phase 将协议移植检索域（two-object colour，P5ad/ae 同材料），
检验监督重写是否跨域存在：
- H-CROSS：检索域同样主动修复（margin 扰动被清除、重注入被修复）
  -> 监督重写是跨域通用机制。
- H-PROP：检索域 margin 扰动直接穿透（CJ29 flip 高）-> 检索域
  margin 是 commitment 类变量，域差异实质存在。

## 材料 / 协议
- 材料：P5H.gen_twoobj(n=200, seed=38681)（P5ad/ae/af 检索域同材料）。
- capture 窗 (29,30,31,32,33)；校准：L29 处绝对范数单位网格
  beta ∈ {0.5..16}，目标 lens margin(cj−ci 视角取反) ≤ −1.0
  （P5ab 口径；检索域 margin 用 P5ac lens_colour cids 口径）。
- 臂：CJ29 / CJ29_B2 / RAND29 / R30-R33（multi-site 重注入，P5af
  同构）；CJ29 全块 margin 轨迹 L29-38。

## 冻结统计量与门
- G1 floor ≥ 0.8（两对象行为地板 1.0）。
- G2 frand ≤ 0.10。
- G3 校准：m29 ≤ −0.5，否则 MACHINERY-FAIL。
- G4 判决（RESTORE_GATE=0.15）：
  - CJ29 flip ≥ 0.50 -> INJECTION-PROPAGATES（H-PROP 成立）。
  - 全部 R 臂 flip ≤ 0.15 -> REPAIR-CROSS-CONFIRMED（H-CROSS 成立）。
  - 存在被修复的重注入块 -> REPAIR-CROSS-BOUNDARY-L{last}。
  - 其余 -> REWRITE-CROSS-MIXED。
  - CJ29 flip ∈ (0.30, 0.50) -> REWRITE-CROSS-MIXED（部分穿透）。
- margin 轨迹描述性落盘，不设门。

## 已知硬伤（预注册）
- 检索域 lens margin 自然值大（P5ac L24 已 3.72）——反转 margin
  所需剂量可能进入载体介质强非线性区；校准门只保证注入点 margin
  反转，不保证下游动力学与算术域同型。
- 绝对范数单位在深层相对变弱（P5af 已声明）；重注入臂为下界证据。
- 检索域无 MARGIN-RESTORED 先例锚（CJ29 门外推 0.30/0.50 分带，
  属新协议首次运行，结果需谨慎外推）。
- 单 seed；读出位 cids（10 颜色 token）。
