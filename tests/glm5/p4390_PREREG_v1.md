# P4386-P4388 后续队列①：类分层混合因果化（零 GPU）

## PREREG v1 — QWEN FLIP DRIVER MARGIN THRESHOLD

**Phase**: P4390　**Title**: AX2 LAYERED FLIP DRIVER　**Target**: glm5
**日期**: 2026-12-16 23:42　**GPU**: 零（全部离线复用冻结 raw）

## 1. 背景与问题

P4388 定案「弱吸引子聚合份额=类分层近确定性混合」，但 qwen ax2+ ks0（水果）
行端点份额跨步 0.286→0.320→0.043→0.083 的「漂移」未因果化。本相分解：
份额漂移的驱动因子是什么？（候选：句级随机漂移 / valid 集成分变化 /
基线端点类边际阈控竞争。）

## 2. 数据源（冻结，零重采）

- `tests/glm5/result/p4388_weak_share_reg/raw_qwen.npz`：ax2+_g8 逐行
  y/c_base/bmargin/ks/ent/valid/step（624=4 步×156）。
- `tests/glm5/result/p4342_margin_decomp/base_qwen_step{1..4}.npz`：各步
  基线 logits（3 类）。行序对齐：step s 的 arm 行 = raw[156(s-1):156s]。
- gemma 对照：raw_gemma.npz + base_gemma_step{1..4}.npz（ax0+_g8，EP=0）。
- EP（qwen ax2+ 端点类）= 1；gemma ax0+ EP=0。
- 定义：mep_i = base_i[EP] − max_{j≠EP} base_i[j]（基线端点类边际）；
  ep 组 = 基线 argmax==EP 的行。

## 3. 探索性标定（已做，门常量由此冻结）

- 逐 ks 逐步复现：ks0 [0.286, 0.320, 0.043, 0.083]；句子级仅 3 翻转句
  （杨树/柳树 step1→0、飞机 0→1@step4）；17 全序列句 stable_neg=14。
- 分解：step1→3 端点数 70→40（−30）；其中 ep 组内流失 58→36（−22，
  占 73%）；非 ep 组端点 12→4（−8）。
- ep 组内 mep 阈控：流失行 med 2.0 vs 保持行 med 5.81；τ=4 分割
  keep_rate 0.957(n=140) vs 0.600(n=90)；池化 ρ(mep,keep)=0.4189。
- 第三类（ks2）行端点计数：qwen 全 4 步 = 0（硬排除）；gemma = 56/56/
  56/68（大量转化，无排除）。
- gemma ep 组 keep=1.0 全四分位（无阈值效应）；非 ep 组转化 0.55-0.66。

## 4. 预注册门（qwen 主判据）

| 门 | 判据 | 常量 |
|----|------|------|
| G-DECOMP | step1→step3 端点数总下降中，ep 组内流失贡献 ≥60% | ≥0.60（探索值 0.733） |
| G-MARGIN-THRESH | 池化 Spearman ρ(mep, keep) ≥0.35 **且** τ=4 分割 gap ≥0.30 | 0.35 / 0.30（探索值 0.419 / 0.357） |
| G-THIRD | qwen 第三类行端点率逐步 = 0 | 0（探索值 190/190） |

锚：
- A1：raw y/ks/valid/step 与 P4388 report 逐步聚合 share 复算一致
  （|dev| ≤ 1e-9）；聚合 share = [0.4286, 0.4267, 0.2609, 0.3151]。
- A2：探索性标定数字逐一复现（ρ=0.4189±1e-3、τ=4 两臂 0.957/0.600、
  分解 73%）。
- A3：gemma 对照数字复现（ep 组 keep=1.0、第三类转化 56/56/56/68）。

排除项：ax2−（EP=0 对称臂）作对称性登记非门；c_base 分离失败作否定性
登记（探索：keep/lost c_base 交叠，AUC 0.644 弱）。

## 5. 判决命名

- qwen 三门全过 → `FLIPDRIVER_MARGIN_THRESH`（份额漂移=基线端点类边际
  阈控竞争流失，非句级随机漂移；弱吸引子份额=基线读数×吸引子拉力竞争）
- 部分过 → `FLIPDRIVER_PARTIAL`（过门项照实引用）
- G-MARGIN-THRESH 败且句级翻转主导 → `FLIPDRIVER_SENTENCE_RANDOM`
- gemma 对照（登记性）：ep 组完美保持+跨组泛化 → `STRONG_ATTRACTOR_NO_THRESH`

## 6. 双口径声明（REPORT_STANDARD_v1）

聚合份额（量）与 ep 组 margin 阈控（机制）分列；机制判决以逐行结构为准，
聚合漂移数字仅作现象描述。

## 7. selftest 陷阱设计

- trap-1：合成 6 行 toy 验证 mep 计算与 ep 组定义（手算期望值）。
- trap-2：锚 A1 逐步 share 复算 vs 冻结 report（容差 1e-9）。
- trap-3：toy Spearman 与 τ-gap 手算值断言。
- trap-4：行对齐断言——raw step s 块的 ks 与 P4340 ks156 逐位相等。
