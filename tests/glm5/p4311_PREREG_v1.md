# P4311 PREREG v1 — 盲预测②：模式绑定组充分性（保留组拆 L39 其余，glm）

冻结时间: 2026-12-16 12:45 (CST)
父相: P4301 盲预测②（AX4 推论④）、P4289（MODEKO_SPEC_K0SPEC_DOSE，
冻结 sup0/sup1 各 64 神经元@L39、rand_idx、KO 臂 red 冻结值）
装置来源: tests/glm5/p4289_mode_ko.py（capture_neurons/P4285 管线逐字复用）

## 1. 目的与命题

盲预测②（P4301 冻结）：保留模式绑定神经元组 + KO L39 其余神经元，
轴写入应保留（模式组充分载体）。

命题 S：keep 组（保留 sup0/sup1 64 神经元、KO 其余 ~13632）own 类
w_state@L39 降幅显著小于 keep_rand 对照（保留 64 随机神经元）。

## 2. 臂（L39=LAYERS-1 神经元置零，其他层不动）

- keep_sup0：KO=setdiff(all, sup0)；own=肉类
- keep_sup1：KO=setdiff(all, sup1)；own=情感
- keep_rand：KO=setdiff(all, rand_idx)；own 两类（对照，预期崩）
- ko_sup1（锚臂）：KO=sup1 本身；复现 P4289 冻结 red（bit 对照
  mode_ko.npz Wk1 emotion red=0.14435）
- sup/rand_idx 从 P4289 冻结 npz 读取（不重算，sha 断言）。

## 3. 读数与判定（冻结）

- red 口径=P4289 逐字：per-pair (nat−after)/nat 组均值（w_state@L39
  pair 差，P4143 位移口径的反向）；rec=1−red。
- G2 门：MODESET_SUFFICIENT if keep_sup0 own(meat) red ≤0.3 且
  keep_sup1 own(emotion) red ≤0.3 且 keep_rand 两类 red ≥0.8；
  MODESET_INSUFFICIENT if 任一 keep 组 own red ≥0.5；
  否则 MODESET_PARTIAL。
- 锚门 G-ANCHOR：ko_sup1 emotion red 与 P4289 冻结值偏差 ≤0.02
  （重跑容差，非 bit 级——KO 臂含大集合置零，浮点重排可容忍小偏差；
  若 >0.02 中止并登记）。

## 4. 已知限制（预登记）

- KO「其余全部」是强干预：keep 组 red 小仅证明 64 绑定神经元对轴写入
  的**必要独占性**（其余可拆），充分性解读需对照「保留 64 个随机不够」
  （keep_rand 崩）成立才闭合。
- 效应量参照：P4289 KO 绑定组 red 仅 0.08-0.18——绑定组本身只承载
  小部分轴写入（P4303 形态分化在 glm 侧的对应物），盲预测②若 pass
  也只覆盖轴写入的小份额；interpretation 限定。
- 单层（L39）单类轴（情感/肉类）；跨层/跨族未覆盖。

## 5. 资源

glm9 GPU：base+4 KO 臂×184 样本×40 层捕获 ≈ 25-40min；≤3h 直接跑。
结果: tests/glm5/result/p4311_modeset_suff/。
