# P4346 PREREG v1 — 注入轴间构成分解（2026-12-16 21:20 冻结）

## 0. 查重

受信中心查询：P4344 候选 (b)（U_src 内轴间构成作为行级有效变量）的
检验为本项目首次登记。材料=P4338 states+P4340 raw flips+P4342 base
（全冻结）；GPU 仅用于单轴 restricted 注入臂的类词读出（<3 min/模型），
串行直接运行。

## 1. 问题

P4344：行级 flip@matched 与 delta 在 U_src 的总投影占比 s_i 零正相关。
候选 (b)：有效变量不是总占比，而是注入 3 向量 v_i=λ_i·(D_i@U_src.T)
在 U_src 三根轴之间的分配模式。本相位 (i) 零 GPU 检验行级 flip 与
逐轴占比的相关；(ii) GPU 单轴 restricted 臂定位哪根轴承载翻转。

## 2. 材料（冻结复用）

P4338 states_{model}_step{si}.npz、P4340 raw flips/ks/kd、P4342 base
npz+edges、U_src=P19.source_subspaces(model,last)。复现锚同 P4344：
raw flips 聚合 vs P4340 gate c1/c8，dev<0.01。

## 3. 设计

- v_i=λ_i·(D_i@U_src.T)（c=1 匹配后注入 3 向量，||v_i||=d0_i）；
  share_ij=|v_ij|/d0_i（逐轴占比，Σ_j share_ij²=1）。
- **零 GPU 主检验**：margin 层内（P4342 层界）ρ(flip@matched(c=1),
  share_ij) 逐轴计算；主统计 ρ_axis=max_j |ρ_j|。
- **GPU 单轴臂（定位性）**：Hp_j = Hr + c·λ_i·v_ij·U_src[j]
  （仅轴 j，自然符号），c∈{1,4}，j∈{1,2,3}，steps1-4；登记每轴 flip
  （哪根轴单独注入即可翻）。
- 对照：全 3 轴臂（P4340 已有）与单轴之和的比较登记（非线性检验）。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-REPRO**：聚合复现 dev<0.01（否则 ANCHOR_FAIL）。
- **主门 ρ_axis（合格 margin 层合并后逐轴 |ρ| 的最大值）**：
  - ≥ 0.30 → **AXIS_LOCUS_CONFIRMED**（行级效能定位到轴间构成，
    P4344 零相关被轴分解化解）
  - < 0.10 → **AXIS_LOCUS_ABSENT**（轴间构成亦不解释——三候选中
    (b) 被否定，重心移向 (a) 读出非线性）
  - 其间 → **PARTIAL_AXIS_LOCUS**
- 登记性：单轴臂 flip 排序与逐轴 ρ 排序的一致性（异向登记异常）。

## 5. 失败动作

任一冻结文件/键缺失 → 中止；合格层<2 → SPARSE_INCONCLUSIVE。
per-sentence 单轴臂 flips 全部落盘 raw npz（冻结纪律，report 含逐步
全表——P4340 缺口教训）。
