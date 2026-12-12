# P6J_BACKFLOW_PREREG_v1 (Phase 3916)

## 目的
P6f（3910）发现 cat 位类几何双峰：L24-32 回升（r 0.90-0.91）。P6b（3903）
定案答案位 L32 前停止读 cat 位。问题：L24-32 回流的类几何是**功能性的**
（参与答案提交）还是**副现象**（镜像实体-检索域重建但无行为作用）？
单点因果干预定界。

## 材料（P6c 冻结 1088 行）
- 全行长 48 单值（无 P6h 宽度 bug 风险），native_states.npz 复用
  Dtrue_L4/Dwrong_L4（192 FALSE_SIB 行方向，s_star=2.0 冻结校准）。
- 捕获：cat span L4/L24、实体 span L4/L24、last logits（一次前向）。

## 臂（均 L24 block 输入处单点干预，之后自然前向至 L40）
1. NAT（基线）
2. REFRESH_L24：cat span → 该行 L4 时刻 cat span 状态（mean-replacement）
3. REFRESH_NORM：cat span 方向保留、逐 token 范数缩放至 L4 范数
   （范数跳变对照——若该臂单独有害而 REFRESH_L24 不更大，为范数混淆）
4. INJ_WRONG_L24：cat span += Dwrong_L4 × s_star=2.0
5. PLACEBO_L24：实体 span → L4 时刻实体 span 状态（matched placebo，
   3913 教训）

## 门（先固定后跑）
- FLOOR：NAT acc ≥ 0.85（沿用 3907 冻结 floor 1.0 应复现）。
- CONTENT-EFFECT ⟺ |acc(REFRESH_L24) − acc(REFRESH_NORM)| ≥ 0.05。
- INJ-EFFECT ⟺ flip(INJ_WRONG_L24) ≥ 0.10（相对 NAT 的翻转率）。
- PLACEBO-EFFECT ⟺ |acc(PLACEBO_L24) − acc(NAT)| ≥ 0.05（须为小）。
- **BACKFLOW-FUNCTIONAL** ⟺ CONTENT-EFFECT 或 INJ-EFFECT
  （L24 cat 位内容参与答案计算）。
- **BACKFLOW-EPIPHENOMENAL** ⟺ 全干预臂 |Δacc| < 0.05 且 INJ flip < 0.10
  （与 P6b 解耦自洽：回流是镜像非功能源）。
- **CONFOUNDED-NORM** ⟺ REFRESH_NORM |Δ| ≥ 0.05 且 CONTENT-EFFECT 不成立。
- MACHINERY-FAIL 备用。

## 意义
FUNCTIONAL → 综合③承载窗机制修正：cat 位在 L24-32 是功能读出源
（与 P6b「L32 前停止读」冲突须重审——可能读出源是 cat 位而非答案位）。
EPIPHENOMENAL → 双峰回升定为检索域重建的镜像溢出，综合③维持，
cat 词位 L24-32 无因果角色。CONFOUNDED → 干预协议须幅度重校准后再判。

## 冻结与执行
- 脚本 tests/gpt5/p6j_backflow.py（freeze 后 .bak+sha256）。
- 6 前向（1 捕获 + 5 干预臂）× 91 packets，GPU 后台约 45-60 min。
- selftest（合成状态替换断言+判决树+范数缩放恒等性）→ smoke（2 组
  子集材料，缩短前向）→ main。
