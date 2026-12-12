# PREREG — ARITH_P5AF_GLM9_REPAIRWIN_v1 (Phase 3892)

## 目标命题（E2，可证伪）
P5ab 判 MARGIN-RESTORED：L29 注入 u_cj（强反转 margin -2.29）后
flip 仅 0.005，margin 在 L29-32 过零恢复——下游存在主动修复计算，
但修复发生的块区间未定位。本 phase 两个加密维度：
1. margin 轨迹加密：CJ29 臂逐块（L29..L38 全部 10 块）读 lens margin，
   定位 margin 过零与恢复完成的块。
2. 重注入臂：在 L29 注入（同 P5ab 剂量 beta29）后再于块 b in
   {30,31,32,33} 输入处重注入同剂量同方向（multi-site patch）。
   若修复计算在块 b 仍然活跃 -> 重注入被再次修复（flip 仍低）；
   若修复计算已结束 -> 重注入穿透（flip 高）。
   修复窗边界 = 最后一个仍被修复的重注入块。

## 材料 / 模型 / 协议
- 材料：P5G.gen_add_fewshot(n=200, seed=38671)（P5ab 同材料）。
- 自然捕获窗 (29,30,31,32,33)；run_arms multi-site（P5X 机器）。
- 臂：
  - CJ29：仅 L29 注入（复现锚 P5ab main flip 0.005）+ 全块轨迹。
  - CJ29_B2：双倍剂量锚。
  - RAND29：随机方向对照。
  - R30/R31/R32/R33：L29 注入 + 块 b 重注入（同 D29）。

## 冻结统计量与门
- G1 floor acc >= 0.95 否则 REPLICATION-DRIFT。
- G2 frand <= 0.10 否则 MACHINERY-FAIL。
- G3 校准 m29 <= -0.5 否则 MACHINERY-FAIL。
- G4 复现：flip(CJ29) <= 0.10 否则 REPLICATION-DRIFT
  （P5ab 主结果 MARGIN-RESTORED 的复现锚；沿用 P5ab 的 f39 持续性
  锚不重测——其值 0.510 距门 0.01 属边界，本 phase 以 CJ29 复现替代）。
- G5 边界判决：RESTORE_GATE=0.15；
  boundary = max b in {30,31,32,33} s.t. flip(R_b) <= 0.15；
  无满足者 -> REPAIR-LOCAL（修复窗不越过 L29-30 前沿，任何重注入穿透）；
  boundary == 33 -> REPAIR-PERVASIVE（修复计算持续至 L33 之后）；
  否则 -> REPAIR-BOUNDARY-L{boundary}。
- margin 轨迹（逐块中位数）作为轨迹证据随判决落盘，不设门
  （探索性描述，防 HARKing：轨迹只描述不进门）。

## 已知硬伤（预注册）
- 重注入臂的第二次注入同样进入载体介质（P5ab 已声明的混淆）——
  R_b 的 flip 低既可能是「修复计算活跃」也可能是「注入剂量在该块
  相对状态范数变弱」（H 范数随层增大）。缓解：剂量为绝对范数单位，
  且 CJ29_B2 提供剂量敏感性参照；但边界解释须谨慎，只作上界证据。
- 单 seed；RESTORE_GATE 0.15 沿用 P5ab，位于 0 与 0.5 之间的
  粗分带。
- f39 持续性锚缺席 -> 若 CJ29 复现失败，本 phase 不能区分
  「机器漂移」与「P5ab 结果不稳」。

## 失败动作
门失败 -> 判决不进账本，转机器审计；CJ29 复现失败 -> 优先比对
P5ab report 的逐项环境（freeze hash、seed、材料）再定性。
