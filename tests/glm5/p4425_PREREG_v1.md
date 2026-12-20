# P4425 PREREG v1 — PART_INTERACTION_DEEP_DIVE

冻结时间：2026-12-18 04:08（v1）。脚本：tests/glm5/p4425_part_interaction_deep.py（sha256 冻结于 result/p4425_part_interaction_deep/ 由 main 写入 report）。

## 输入与材料
- 唯一输入：`tests/glm5/result/p4413_part_state_slots/states_glm.npz`
  （states (40,378,4096) float32，sha 0faed5d4 前缀，P4415 冻结引用）。
- H = states[39][:270].reshape(3,6,3,5,4096)，L39=index 39，网格行序
  st→e→p→c（P4413 build_rows）。**零 GPU**：无模型前向，纯 numpy。

## 分析（注册）
- **A1 台账锚**：P4413 anova 机制本地副本（冻结模块不动）。能量分解
  分量须与 P4413 冻结 report 逐项吻合 |dev|<5e-4：
  part .12349 / state .22205 / se .07400 / sp .02306 / sc .02184 /
  ep .03203 / ec .02794 / pc .03354 / res .08854。
- **A2 LOEO 泛化**（回应 P4421/P4424 复核缺口「ep>ec 排序缺泛化检验」）：
  折=6 实体留一。在其余 5 实体上拟合 μ/主效应/两两交互。留出实体预测：
  - 基线 pred0 = μ + main_s[s] + mean_e(5 已知实体) + main_p[p]
    + main_c[c] + I_sp[s,p] + I_sc[s,c] + I_pc[p,c]
    （实体无关交互精确已知→计入基线）。
  - 臂：se/ep/ec 各加其 5 已知实体平均 profile（I_se.mean(axis=entity)、
    I_ep.mean(axis=entity)、I_ec.mean(axis=entity)）。
  - 每折 r_arm=(SSE0−SSE_arm)/SSE0；快速恒等式
    SSE_arm = SSE0 − 2·Σ prof·M + (n_cells/dim)·Σ|prof|²
    （M=err0 逐槽级格和），selftest 含与直接 SSE 的逐位一致性断言。
  - **置换零假设**（破坏槽对齐、保能量）：profile 非实体轴行置换
    （se 置换状态行、ep 置换部分行、ec 置换颜色行），n_perm=2000
    （smoke=64），seed=4425，跨 6 折合并取均值分布→q999。
- **A3 绑定方向库**（P4426 选择性编辑交付物）binding_lib.npz：
  mains(4)+mu、6 张交互表、全网格迁移 profile prof_se/ep/ec、
  color_diff (6,3,4,W)=逐(实体,部分)色差向量
  [黄−红,黑−红,绿−红,白−红]（状态边际化，P4417 同口径）、
  global_color_diff (4,W)、名称表。

## 门与判决（全分支合法）
- **G-ANCHOR**：A1 任一分量 |dev|≥5e-4 → 判决 `PINT_ANCHOR_FAIL`
  （仪器故障，A2 不判读），仍导出方向库。
- **G-GEN**：
  - `PINT_GEN_EP_FIRST`：mean(r_ep) > q999(null_ep) 且
    median_folds(r_ep−r_ec) > 0；
  - `PINT_GEN_EC_FIRST`：mean(r_ec) > q999(null_ec) 且
    median_folds(r_ec−r_ep) > 0；
  - `PINT_GEN_TIE`：其余（含双方均不过 q999 或方向不一致）。
- se 臂只报告不进门（其 profile 按状态索引，语义上为状态×实体残差
  结构，无 ep/ec 对抗含义）。

## 诚实边界
- 6 实体小网格=机制形态测量，非普查；迁移假设=「平均 profile 可
  代表新实体」（留出实体主效应未知，用 5 已知实体均值代替，登记）。
- 状态词长度混杂（放久了的 +1 字）随主效应继承（P4413 登记）。
- 本相位不解释交互的**语义内容**（绑定 vs 低级统计），只测其
  **跨实体泛化**；语义归因由 P4426 干预实验裁决。
- 零模型前向：结论限 L39 态空间几何，无行为级证据。
