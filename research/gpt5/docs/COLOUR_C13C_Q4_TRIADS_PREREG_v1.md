# COLOUR_C13C_Q4_TRIADS_PREREG_v1

- 日期：2026-12-07 21:30（预注册先于 freeze）
- 模型快照：Qwen3-4B BF16（`models/hf/qwen3-4b`，引擎 kv_bf_qwen4，与 C8–C13b 同源）
- 脚本：`tests/gpt5/unaided_colour_c13c_q4_triads.py`（由 C13b 脚本派生，派生器 `tests/glm5_temp/derive_c13c.py`）

## 1. 研究问题

C13b（Phase 3810，PAIR-INTERACTIVE）确立读取端三区结构：B0 载入主导（成对全 COVER）、B1/B2 纠偏冗余（REDUNDANT，B1B2 Δ=−0.775）、B3 近可加区（与 B0/B1/B4/B5 四对全 ADD）。B3 是 C11 第三通路（ADDITIVE-MIXED 带内可加分量）的唯一候选落点。本轮检验 **B3 独立性假说**：B3 与两区的可加性是否外推到三元组合；并细分 B3 亚带对照 C14 B3a[18-20] 二次载入。

## 2. 材料与臂

- 80 物体（与 C13/C13b 同生成器，前 40 与 C7 归档逐位锚，R-MET-55/57）；wrong=(winner+5)%11；MATERIAL_TAG=unaided-colour-c13c-q4-triads.material.v1。
- 14 臂 × 80 物 × 2 帧 = 2240 行：
  - base、near-k4（4 句错误教学）
  - near-k4-blockB0..B5（6 单带臂，同 run 重测份额）
  - near-k4-blockB3a[18-20]、blockB3b[21-23]（B3 亚带，常量等分）
  - near-k4-blockB0B3B4 / B0B3B5 / B1B2B3 / B3B4B5（4 三带臂，层集并集阻断）

## 3. 主判（预注册，判决后不调阈值）

- flip4 = flip(near-k4)；s_i = flip4 − flip(blockB_i)（同 run）。
- Δ3_ijk = flip(ijk) − [flip4 − s_i − s_j − s_k]。
- 全部 4 臂 |Δ3| ≤ 0.10 → **TRIPLE-ADDITIVE**（E+1：B3 独立性成立，C11 第三通路落点确认）。
- ≥1 臂 |Δ3| > 0.10 → **TRIPLE-INTERACTIVE**（E+1：逐臂对照 C13b r_ij 矩阵归因破缺位置），逐臂分型 ADD/COVER（|flip−min(单带)|≤0.05）/REDUNDANT（Δ3<−0.10）/MIXED。
- 技术门败 → TECH-FAIL；基线硬门（base keep_prior ≥ 0.60）败 → NULL-BASELINE-ABSENT。

## 4. 门

- roundtrip 2240/2240 逐位；每臂首包 repeat 逐位相等；teach 臂 logits 差 >0。
- 层特异门：6 单带 + 2 亚带（起点前逐位==0）+ 4 三带（因果上游 <min(三带起点) 逐位==0，R-MTH-39 第五例定义）。
- 复制锚（报告非门）：flip4 vs C13b 0.7125；单带 flip vs C13b（B0=0.000/B4=0.050/B5=0.438）；B0B3B5、B0B3B4 flip ≤ B0 单独 + 0.05（B0 载入主导 COVER 外推）。

## 5. 副报（非门）

- B3a/B3b 亚带 flip 与份额拆分（s3a+s3b vs s3；对照 C14 B3a 二次载入）。
- Σ share closure（对照 C13b 1.1625）。
- 词位 dom 全曲线（D25 剖面）。

## 6. 预算与功效

- n=80 物 × 2 帧/臂（n_required=79，C10 achieved 0.807）；Δ3 MDE≈0.10（D19/D23）。
- 2240 行 × ~0.15s/行 ≈ 340s/段；CAP=2400s（投影门 <1200s）。smoke=rehearsal=全部 14 臂。
- R-MTH-42：selftest 合成数据覆盖 TRIPLE-ADDITIVE / TRIPLE-INTERACTIVE / TECH-FAIL 三判决档；launch 门键名（sub*/tri*）与 acquire 汇总键逐处对照自查通过。

## 7. 范围与局限

单模型单任务域（Qwen3-4B 颜色），不推广跨模型（D10/D22）；三带臂为层集并集阻断，无法区分窗内读取重叠与跨带功能依赖；B3 亚带为常量等分，非自适应窗。
