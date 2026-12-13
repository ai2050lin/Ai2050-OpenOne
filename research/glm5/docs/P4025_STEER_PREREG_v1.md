# P4025 预注册：类算子 steering 干预检验——同帧 vs 跨帧迁移（未决 8 干预级）

**日期**：2026-12-12 09:57（取号 4025，脚本冻结前）
**模型**：GLM4-9B（kv_bf_glm9，注入层 L34）。材料：P4020 36 实体（12 类 × 3，GLM 已开封，exploratory）。

## 1. 动机与命题

帧条件化定律（v2.3）建立于预测/观察级证据：帧内类结构稳健（迁移 0.89-0.95），帧间 Δ 全重建。未决 8 问：**类级结构在干预级是否跨帧可迁移**——用 Q0 帧的类算子去 steering 另一帧的读出位，是否仍有效？

## 2. 设计

- **帧（前缀）**：F0=''、F1='其实，'、F2='一般来说，'、F3='在通常的分类里，'（继承 4022 v1 前缀表）。前缀位于类词之前 → 类词预测位的真实状态随帧变化（区别于 4022 v1 的句尾 Δ 读出，彼时前缀不动尾位）。
- **ops（LOEO）**：每帧 f、每类 c：类算子 op^f(c) = 帧内该类 **其余 2 实体** 的 mean Δ（isa−base 全句 @ width−2，L34）——被 steer 实体不进自己的 op（LOEO 盲）。每帧 288 句 forward（4×72）。
- **注入**：stem = f'{prefix}{e}是一种'（类词为预测目标）。运行 block 0-33 → `xb[:, r1] += α·op`（r1=width−2，即「种」位，其状态预测类词首 token）→ block 34-39 → model.logits。
- **剂量**：α_nat = median_e‖Δ_e^F0‖ / median‖h_stem(r1)‖；剂量网格 {0.5, 1, 2}×α_nat。
- **对照臂**：随机向量（固定种子高斯单位 × mean‖op‖，同剂量同位置）。
- **臂清单**（每臂 36 实体批量）：baseline（4 帧）；same-frame LOEO op（4 帧 × 3 剂量）；cross：F0 op → F1/F2/F3 stems（3 帧 × 3 剂量）；random control（4 帧 × 3 剂量）。
- **效应量**：Δlogit(true class 首 token，相对 baseline)。特异性描述：错类 op 注入时 Δlogit(错类首 token)。

## 3. 冻结判决门

- **G-S1（同帧有效性）**：α_nat 剂量下，F0 op→F0 stems 的 median Δlogit(true) > 0 且 median > random 臂 median（置换符号检验 p<0.01，n=36）→ PASS。
- **G-S2（跨帧迁移）**：transfer_ratio = median(Δlogit_cross) / median(Δlogit_same) ≥ 0.5（α_nat）→ PASS。
- **总判决**：S1∧S2 → **INTERV_TRANSFER**（类级结构干预级跨帧可迁移）；S1∧¬S2 → **INTERV_FRAMEBOUND**（帧条件化在干预级成立）；¬S1 → **STEER_INEFFECTIVE**。
- descriptive：剂量曲线、各帧 baseline 真类首 token top-1 率、错类 op 特异性。

## 4. 预测（冻结）

预测 S1 PASS（类算子在帧内是真结构）；S2 悬——预测级迁移 0.9 但帧间坐标系重建 ~90°，干预级迁移可能远弱于预测级（预测类算子追平的是帧内排序，steering 直接加向量对坐标系敏感）。若 S2 FAIL：帧间不仅 Δ 不可比，**干预算子也不可迁移**——帧条件化升级为干预级事实。

## 5. 失败动作

G-S0 baseline top-1 率 <30% 时 stem 设计不可用，改换 stem 模板（记录后重设计，不翻门）；其余意外照实记录。

## 6. 边界

单模型 exploratory；类词首 token 比较（多 token 类词只比首 token）；LOEO op 仍来自同帧同类其余 2 实体（n=2 方差大）；效应量是 logit 层读数，不涉及行为生成。
