# P4392 PREREG v1 — GEMMA SUM ARM CLASS STRATIFY（队列③，零 GPU）

**Phase**: P4392　**Title**: GEMMA SUM ARM CLASS STRATIFY　**Target**: glm5
**日期**: 2026-12-16 23:57　**GPU**: 零（复用 P4387 raw_gemma）

## 1. 问题

P4387 gemma `DIRECTION_DOMINATES`：sum 臂方向赢 0.9815、内容 ≤1.4%。
本相检验：方向独占下逐 ks 分解是否同样均匀确定（对照 P4388 qwen 弱吸引子
的类分层确定性混合，逐 ks 极差 0.87-0.95），并定位内容逃逸（若有）的分层。

## 2. 口径与数据源

- P4387 gemma：PUSH_AX=1、EP_P=1/EP_M=0（P4363 定案：轴 1 +γ8 塌类 1、
  −塌类 0）；delta=wrong-donor（内容类 dc=kd[wrong]）。
- P4387 raw_gemma.npz（am+logits×8 臂×4 步）+P4374 raw_gemma（wrong）+
  P4340 raw_gemma（ks/kd）。
- 池化行集=全 624 行（4 步×156；gemma P4387 门为 amb 排除口径，本相主门
  用全行分层口径=与 P4388 qwen 分解同构可比）。

## 3. 探索性标定（冻结依据）

- g8 sumP 逐 ks dirwin [0.981, 0.981, 0.995] 极差 0.014；sumM 全 1.000
  （极差 0）。对照 qwen 弱吸引子逐 ks 极差 0.87（P4388）。
- dc 分层 g8：sumP [0.986, 1.000(dc1=agree), 0.981]、sumM 全 1.000。
- g4 内容逃逸分层显现：sumP dc2 行 con=0.173（ks2 行 0.197）、dc1
  （agree）0.971 方向；sumM 逃逸 ≤0.013——逃逸仅 pushP 侧、剂量依赖。
- delta donor_hit（gemma）逐步复算 [0.827, 0.814, 0.853, 0.994]（qwen
  同表；gemma 需 main 复算后核对，容差 5e-3）。

## 4. 预注册门（g8 主判据）

| 门 | 判据 | 常量 |
|----|------|------|
| G-UNIFORM | sumP/sumM g8 逐 ks dirwin 极差 ≤0.05 且 min ≥0.95 | ≤0.05 / ≥0.95 |
| G-AGREE | agree 行（dc==ep）g8 conwin = 1.0 | =1.0 |

锚：
- A1：P4387 report gate sumP_g8 dirwin 0.9815/conwin 0.0144/n_amb=104
  复算（5e-4 / 5e-3 / 精确）。
- A2：pushP/pushM g8 am 端点纯度 = 1.0（位级）。
- A3：dc 构成 [52, 26, 78] 恒定。

登记（非门）：g4 内容逃逸的 dc 分层（sumP dc2 行 con 0.173）与符号不对称
（sumM 无逃逸）——剂量依赖逃逸结构，供理论 v3.57 引用。

## 5. 判决命名

- 双门全过 → `DIRDOM_UNIFORM_NO_STRATIFY`（方向独占无类分层混合；gemma
  强吸引子与 qwen 弱吸引子类分层[P4388]构成两极定案）
- G-UNIFORM 败 → `DIRDOM_STRATIFIED`
- G-AGREE 败 → `DIRDOM_PARTIAL`
