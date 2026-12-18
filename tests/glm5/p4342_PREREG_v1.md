# P4342 PREREG v1 — base 边际协变量分解（2026-12-16 21:08 冻结）

## 0. 查重

受信中心查询：P4340 硬伤①（同剂量效能降 4× 与 base_med 翻倍混杂）
的协变量分解为本项目首次登记，无同类测试。材料=P4338 冻结 states +
P4340 per-sentence raw flips（均已落盘），GPU 仅用于重算逐行 base 类词
logits（<2 min/模型），串行直接运行。

## 1. 问题

P4340：匹配剂量（=步 0 剂量）下 flip 0.808→~0.22，8× 恢复 0.78。
两种解释不可区分：(a) base 类边际翻倍（8.3→15.7）抬升写入门槛——
剂量需求等比放大，通道本身无变化；(b) U_src 子空间在生成态中的
真实效能损失（状态部分移出/读出几何改变）。本相位用逐行 base 边际
作协变量分解两者。

## 2. 材料

- P4338 states_{model}_step{0..4}.npz（行序=P4319 F1 断言）。
- P4340 raw_{model}.npz：`{si}:src_dm_c{c}` per-sentence flip（nan=invalid）、
  ks/kd 数组。
- GPU 只重算 base=自然 Hr 的类词 logits（与 P4338/P4340 位级同源），
  锚：每步 median(base[ks]) vs P4338 report base_med，dev<0.05。

## 3. 设计

- margin_i = base_i[ks] − max_{j≠ks} base_i[j]（>0 为 ks 胜出边际）。
- valid 与 P4338/P4340 同口径（argmax(base)==ks）。
- 分层：steps1-4 valid 行合并后按 margin 四分位切层（层界冻结），
  step0 valid 行按同层界归层。
- 主比较：每层内 flip_step0(c) vs flip_late(c)（steps1-4 合并），
  c∈{1,2,4,8}；只统计双侧 n≥10 的层，稀疏层登记不进门。
- 辅助：线性概率模型 flip01 ~ [log_dose, margin, is_late]（LS，逐行，
  dose=匹配剂量×c），报告 is_late 系数（margin 控制后的晚期残差效应）。
- 剂量需求：每层插值求 flip=0.5 的 c 阈值 c50。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-ANCHOR**：五步 base_med dev<0.05（否则 ANCHOR_FAIL 中止）。
- **主门（合格层的 c=1 层级差距 |flip_step0−flip_late| 均值 gap1）**：
  - gap1 < 0.15 → **MARGIN_EXPLAINS**（P4340 效能降全归因 base 边际，
    「门槛抬升」解释成立，U_src 无真实效能损失）
  - gap1 ≥ 0.30 → **RESIDUAL_EFFICACY_LOSS**（margin 控制后仍有大
    残差=真实效能损失）
  - 其间 → **MIXED_MARGIN_PARTIAL**
- **一致性检查**：is_late 系数方向与 gap1 同向（异向=登记异常）。
- rand/rand 对照不适用（本相位无注入新臂，全部复用 P4340 已冻结 flips）。

## 5. 失败动作

P4340 raw 缺失任一键 → 中止不重算；层稀疏（合格层<2）→ 判决
SPARSE_INCONCLUSIVE 并登记。
