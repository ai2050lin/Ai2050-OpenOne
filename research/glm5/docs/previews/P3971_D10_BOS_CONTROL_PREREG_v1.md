# P3971 (D10) BOS 敏感性对照：gemma 带内分布裁决 Θ 缺位 — 预注册 v1

[2026-12-11 18:26 取号 3971；冻结 sha 见 tests/gpt5/result/p3971_d10_bos_control_freeze.txt]

## 目的

P3970 硬伤#1：gemma 训练强制 BOS，协议 add_special_tokens=False 使模型在严重
OOD 区运行（NAT 9.15 vs GLM 同句 4.03），D9 的 Θ 缺位可能是 OOD 效应而非机制
缺位。本轮给每句**前置 BOS**（其余协议逐字不变），使模型回到带内分布，裁决：

- H1（OOD 解释）：带内后 Θ 方向分离恢复（≥0.3）且调谐 near<far → D9 缺位=OOD。
- H2（真缺位）：带内后分离仍 ≈0 → Θ 方向项条件化成立，写入 THEORY v4。

协议唯一改动 = 序列前置 BOS（pos0 变为 BOS 位），KO/注入/读出仍全部锚定 pos0。
次要登记：pos1（内容首位）扫描——带内时巨放电族位于 BOS 位还是内容首位。

## 冻结要素

- 材料：NEUTRAL 32 句（3954 逐字）；每句 enc = [BOS_ID] + encode(s,
  add_special_tokens=False)；BOS_ID = tok.bos_token_id（assert==2）。
- 引擎：tests/glm5/kv_bf_gemma3.py（不变，逐位等价校验已于 P3970 完成；
  启动 assert 引擎文件 sha 等于 P3970 冻结值 c6d9a194…）。
- CE 口径：P3970 结构（sh 双列掩码）逐字复用，仅 batch 构造含 BOS。
- 位置纪律：(pos==0)&vb 锚 BOS；(pos==1)&vb 仅作扫描登记。
- SEED=39711；SITE=32；SCAN_MAX=12；门与臂集合与 P3970 逐字相同（KO1-32/
  KO16RAND/R17_32/R15-90×2/R180/OFFα×4/RANDs×3/KO16b/KOd16/KOd4/KORAND16）。
- D9 锚（只读对照）：NAT=9.1503、KO16=+0.2147（report.json 脚本读入，禁记忆）。

## 门（main 判）

- **G-NAT 带内确认**：NAT_BOS ≤ 9.1503 − 0.5（显著回带内；若不降反升则本轮
  「带内」前提作废，如实登记，H1/H2 均不可裁）。
- **G-P1 现象**：pos0（BOS）Lstar 处 top1 ≥ 5×（其余单元中位数）。
- **G-P2a 剂量峰**：|d| 峰臂 ≥ 0.03；**G-P2b 随机干净**：|KO16RAND|<0.02 且
  |R17_32|<0.05。
- **G-P3a 方向分离**：|d(OFF α=1) − mean(rand3)| ≥ 0.3；**G-P3b** near<far。
- **G-P4a Δ 单元**：|Δ| ≥ 0.05 且 KOd16 > KORAND16。
- **G-consistency**：KO16b 与 KO16 差 < 5e-4。

## 登记（不作门）

γ_BOS（H1/H2 裁决辅证）、镜像 d(R180)、pos1 扫描形态、α 剂量曲线形状。

## 失败动作

任一门 FAIL 如实登记。G-P1 FAIL（BOS 位无放电族）→ 改用 top 能量单元照常执行
并标注「现象缺位」；γ 与 Θ 登记仍有效。
