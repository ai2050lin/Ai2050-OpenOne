## Phase 4399 — SUM γ=1 DOSE POINT（DOSE_THRESHOLD_LOWER_BOUND）

- 日期：2026-12-17 00:30 ｜ GPU：极小（g1 四臂×4 步采集 ~12s） ｜ 判决：**DOSE_THRESHOLD_LOWER_BOUND**
- PREREG：`tests/glm5/p4399_gamma1_PREREG_v1.md`（sha 见 report） ｜ 脚本：`tests/glm5/p4399_gamma1_dose.py`
- 产物：`tests/glm5/result/p4399_gamma1_dose/`（raw+report）

### 结论

γ=1 补点定位内容写入阈值下界：**dc0 内容赢率 γ=1 仍上升**（g1 0.7115 > g2
0.6635 > g4 0.5865 > g8 0.3750 全四点剂量单调）→ 内容写入阈值下界 < γ=1；
聚合逃逸率 g1 0.3013 < g2 0.3349 < **g4 0.3686 峰** > g8 0.2532——γ=4 竞争窗口
峰值在完整四点曲线下维持（低剂量侧谷形确认）。判决措辞为描述性定位
（「阈值下界 < γ=1」），非真实阈值主张（P4396 TAU_DESCRIPTIVE_TIE 纪律）。

### 门

- G_CONTENT_LOWER：win_g1 0.7115 > 0.6635 ✅
- G_ESC_VALESIDE：esc_g1 0.3013 < 0.3686 ✅
- G_DIRP_DOSE（registered）：sumP dirwin g1 延伸（见 report dose_curve）
- G_PUSH_ANCH（registered）：pushM 端点率 g1 0.6987 < g2 0.8526 < g4 0.9712 <
  g8 1.0——方向拉力强度四点剂量单调，γ=1 方向纯度显著回落（0.70）=
  低剂量方向写入效率衰减首个深降点

### 锚

A1 冻结复算（P4387 g8/g4 + P4395 g2 全部 11 键 round4）dev max **4.6e-5** ≤
5e-5（pushM_g4_ep 贴边过）；A2 g1 am 形状/取值过。

### 方法学

- A1 复算含双源 raw（P4387 g8/g4 + P4395 g2），REF 表新增 g2 四键——
  跨相位冻结值复算纳入锚的首次实践
- dev 4.6e-5 贴 5e-5 容差边缘：round4 存储值+GPU f32 重跑的正常量化噪声，
  无需勘误；后续冻结复算若贴边应报 dev 明细（已入 report）
- 装置零新代码路径：import P87.load_core + cls_logits_batch 逐字复用
  （P4395 同款），selftest/smoke 无 trap

### 理论接口

律 2 v3.18 ⑧‴++剂量面四点定形：内容赢率单调（γ=1 下界<1）、聚合逃逸率
γ=4 峰=竞争窗口、pushM 方向纯度四点单调且 γ=1 深降（0.70）——「方向写入
效率衰减在低剂量侧加速」登记；与 P4398 真空塌缩衔接：γ↓ 内容拉力↑ 相对
方向拉力↑ 更快 → 端点互毁窗口收窄。
