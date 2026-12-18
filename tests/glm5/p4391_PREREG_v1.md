# P4391 PREREG v1 — QWEN SUM SIGN CHANNEL LOCATE（队列②，零 GPU）

**Phase**: P4391　**Title**: QWEN SUM SIGN CHANNEL LOCATE　**Target**: glm5
**日期**: 2026-12-16 23:52　**GPU**: 零（P4387 raw 全量已落盘 am+logits；原队列标注「GPU 小」因 raw 齐备降为零 GPU）

## 1. 问题

P4387 qwen 探索性 SIGN_SPLIT：sumP/sumM 方向赢率 0.606/0.543（valid 池化、
amb 排除后=conflict 行内率）。本相定位反差通道：符号不对称（方向 +/− 对
内容拉力不等）vs 成分效应（conflict 集的 dc 构成差异）。

## 2. 关键口径（标定时确认）

- P4387 qwen sum 臂 delta = **wrong-donor delta**（内容类=dc=kd[wrong]；
  P4374 装置，delta_only donor_hit 0.827-0.994 逐步）。
- 端点：EP_P=2（pushP 全落类 2）、EP_M=1（pushM 全落类 1；P4363 定案）。
- agree/conflict：agree_X = (dc==EP_X)；conflict = 其余。
- **report 口径澄清**：P4387 gate 的 dirwin 已排除 amb（=agree）行，
  0.606/0.543 是 conflict 行内池化率。
- 数据源：P4387 raw_qwen.npz（am+logits×8 臂×4 步）+P4374 raw（wrong）+
  P4340 raw（kd）+P4342 base。

## 3. 探索性标定（冻结门常量依据，g8 池化）

- agree 行：dirwin=1.000 全步全臂（sumP agree n=78/步、sumM agree n=26/步），
  conwin 亦 1.0——内容与方向一致时完美共存。
- conflict 行：dir+con ≈ 1.0（sumP 0.606+0.388=0.994；sumM 0.537+0.375=0.912
  → 余量落第三类）=二选一竞争。
- per-dc conflict 率：dc0 行 P 0.649/M 0.625（共有行配对差 +0.024）；
  sumP-conflict 独有 dc1 行 0.519；sumM-conflict 独有 dc2 行 0.478。
- 构成：sumP conflict 集 = dc0(66.7%)+dc1(33.3%)；sumM conflict 集 =
  dc0(40%)+dc2(60%)。
- Oaxaca 三项分解（g8）：Δ=0.069 = 成分项 (w0P−w0M)·r0 +0.170、
  非共有行净差项 −0.114、率差项（符号不对称）w0M·(r0P−r0M) +0.010。
  符号不对称贡献 0.010/0.069 ≈ 14%。
- 剂量对照（登记）：g4 内容赢率升（dc0 sumM con 0.587 vs g8 0.375；
  dc1 sumP con 0.894 vs g8 0.462）——方向赢率随 γ 上升。
- 读出线性度（登记）：Ls vs Lp+Ld−base corr 0.867-0.953、argmax 一致率
  0.686-0.968——读出近似线性、判决级非线性修正。

## 4. 预注册门（g8 主判据）

| 门 | 判据 | 常量 |
|----|------|------|
| G-AGREE | agree 行 dirwin = 1.0（逐步×双臂 8 格） | =1.0 |
| G-CONFLICT-BINARY | conflict 行 dirwin+conwin ≥ 0.95（逐步×双臂） | ≥0.95 |
| G-COMP-DECOMP | 反差中符号不对称（率差项）贡献绝对值占比 ≤25% | ≤0.25（标定 14%） |

锚：
- A1：P4387 report gate 数字复算（sumP/sumM dirwin 0.6063/0.5428、
  push dirwin 1.0、dc_table 三行，容差 5e-4）。
- A2：delta_only donor_hit 逐步复现 [0.827, 0.814, 0.853, 0.994]（5e-3）。
- A3：dc uniq [52, 26, 78] 逐步恒定。

排除：γ=4 臂与线性度作登记非门；kd 口径探索中误用（应为 dc）已修正留档。

## 5. 判决命名

- 三门全过 → `CONTEST_COMPOSITION_DOMINANT`（反差=conflict 集 dc 构成差异
  主导；符号不对称仅小项；共现竞争=二选一赢者通吃+agree 完美共存）
- G-COMP-DECOMP 败（率差 ≥25%）→ `CONTEST_SIGN_ASYMMETRIC`
- G-AGREE/G-CONFLICT-BINARY 败 → `CONTEST_PARTIAL`
