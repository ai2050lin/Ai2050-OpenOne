# P4374 PREREG v1 — 错类 donor 重放的内容身份对照（2026-12-16 22:44 冻结）

## 1. 背景

P4371 判 ORTH_GAIN（fullD_c1 own 0.9895/0.4593 vs U_src 限制 0.2178/
0.2322），登记首要替代解释=「换读内容级 trivial 写入」（D=donor−recipient
态差，donor 上下文显式含 kd 类内容身份）。本相位用**错类 donor 对照**
直接裁决：fullD 的类改写跟随「注入 delta 的 donor 类」还是「recipient
自身的目标类」。

## 2. 假设

- H_CONTENT（trivial 身份）：改写目标=注入 delta 的 donor 类——
  错类 donor 重放应把句子改写到**错误 donor 的类**。
- H_STRUCT（结构化信号）：改写目标=recipient 自身 kd——错类 donor
  重放仍改写到 kd_i（delta 场携带逐句目标信息，donor 类无关）。
- H_SAMED（类级内容充分）：同类异行 donor（kd_j==kd_i，实体不同）
  重放仍达 own_kd≥0.6 → 类级内容足够，行级身份不必要。

## 3. 臂（每模型，si=1..4，冻结口径=P4371 同构）

材料：P4338 states（Hr/Hd）、P4340 raw（ks/kd）、P4342 base（valid）、
U_src、λ_i=P4371 同式（逐行 d0/ds）。

| 臂 | 注入 | 检验 |
| --- | --- | --- |
| fullD_c1 | Hr + λ[:,None]·D_i | P4371 位级锚 |
| wrong_c1 | Hr + λ[:,None]·D_j(i)，j(i)=最小下标≠i 且 kd_j≠kd_i | H_CONTENT vs H_STRUCT |
| samed_c1 | Hr + λ[:,None]·D_j(i)，j(i)=最小下标≠i 且 kd_j==kd_i | H_SAMED |

j(i) 为确定性扫描（row order 即 P4340 raw 行序）。

## 4. 指标与门（池化 steps 1..4，valid 内）

- fullD 锚：am 与 P4371 raw `fullD_c1_am` 最大不一致 <0.02（预期 0）。
- wrong_c1：记 own_kd_i（=recipient 目标）、donor_kd_j（=注入 donor
  类）、own_ks、other。
- **G_CONTENT**：donor_kd_j ≥ 0.6 → CONTENT_IDENTITY。
- **G_STRUCT**：own_kd_i ≥ 0.6 → RECIPIENT_STRUCTURE。
- 两者皆 <0.6 → SCATTER_DESTROYED（错类注入破坏态，不解释）。
- **G_SAMED**：samed own_kd ≥ 0.6 → CLASS_CONTENT_SUFFICIENT；
  <0.35 → ROW_IDENTITY_NEEDED。

## 5. 判决映射

- ANCHOR_FAIL：锚失败（中止）。
- CONTENT_IDENTITY_BOTH：G_CONTENT 双模型过（trivial 解释定案）。
- RECIPIENT_STRUCTURE_BOTH：G_STRUCT 双模型过（结构化解释成立，
  撤销 trivial 登记）。
- SPLIT_{qwen 标签}_{gemma 标签}：模型分歧。
- SCATTER_{...}：破坏态。

## 6. 纪律

- 全部门先冻结本文件后跑；report 含逐步全表+逐行 donor 映射统计；
  selftest 含 donor 配对确定性/注入行映射/spec 代数/P4371 锚复算
  四陷阱。
