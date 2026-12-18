# P4398 PREREG v1 — DC2 TEAR ROW GEOMETRY: VACUUM COLLAPSE TEST（零 GPU）

## 目标

P4394 v1.2 早步 regime 机制化：dc2 行 sumM g8 step1 逃逸落类 0 的「撕裂」几何检验。
候选机制 H-VAC（真空塌缩）：push 拉力压死类 2 端点、delta 内容拉力压死类 1 端点，
两拉力互毁，类 0 作为基线旁观者相对胜出——类 0 无定向正拉力（与 P4394 pushM
dc0 行 0/208 非吸引子一致）。对照 H-GEO（两拉力向量和垂直分量）：若撕裂由
态空间垂直分量驱动，则类 0 读数应有定向正贡献。

## 数据源（全冻结，零 GPU）

- P4387 raw_qwen.npz：四臂 sum/push/delta logits+am（g8/g4，step1-4）、ks/kd/wrong/dc
- P4342 base_qwen_step{s}.npz：基线 logits
- dc 口径 = kd[wrong]（P4394 v1.2 定案，禁 ks[wrong]）

## 定义

- 逃逸行（esc）：dc==2 且 sumM_g8_am(step)==0
- Δpush = pushM_g8_logits − base；Δdelta = delta_only_logits − base；
  Δsum = sumM_g8_logits − base
- 交互项 e = Δsum − Δpush − Δdelta（logits 域四项分解；rmsnorm 非线性使 e≠0，
  e 的大小=加法外推失效幅度）
- 同向对照 sumP：pushP 端点=类 2=dc（P4387 PUSH_CFG qwen (0,2,1)），
  push 与 delta 内容同向 → 无撕裂预测

## 主门（四门全过 → TEAR_VACUUM_COLLAPSE）

- **G-OPPOSE（互毁符号）**：step1 esc 行中 Δpush[:,2]<0 且 Δdelta[:,1]<0
  份额 ≥ 0.9（标定 1.000，n=47）
- **G-ADD-FAIL（加法外推否证）**：step1 esc 行中 e[:,0]>0 份额 ≥ 0.8
  （标定 0.9149，n=47）
- **G-KS-STRAT（基线余量豁免）**：step1 g8 逃逸率分层——ks1 ≤ 0.1、
  ks0 ≥ 0.7、ks2 ≥ 0.7（标定 {0: 0.9231, 1: 0.0, 2: 0.8846}，各层 n=26）
- **G-CTRL-SAME（同向对照）**：sumP_g8 step1 dc2 行逃逸率（am==0）≤ 0.05
  （标定 0.0，n=78，分布全落类 2）

## Support 表（registered，无门）

- S1 step2 四门复测表（G-KS-STRAT 预期衰减：标定 {0.8077, 0.0769, 0.3462}）
- S2 g4 剂量 support（G-OPPOSE 标定 1.000、G-ADD-FAIL 0.9434）
- S3 单臂参照：pushM/delta_only 臂 dc2 行落点分布（逃逸 vs 幸存行 delta 命中）
- S4 交互谱：esc 行 |e| 逐类中位（标定 step1 [3.12, 5.88, 7.02]）
- S5 真空构成：esc 行 add0=Δpush_0+Δdelta_0 中位（标定 −5.50）vs Δsum_0 中位
  （标定 +0.44）——定向压制被交互抬升补偿，类 0 近乎原地

## 锚

- A1: step1 g8 esc n == 47
- A2: step1 g8 esc 行 ks 分布 == [24, 0, 23]
- A3: sumP_g8 step1 dc2 行落点 == [0, 0, 78]
- A4: step1 esc e[:,0] round4 中位 == 3.1250

## 判决

- 四门全过 → TEAR_VACUUM_COLLAPSE（撕裂=真空塌缩机制定案；禁「垂直分量」引用）
- G-OPPOSE 或 G-ADD-FAIL 败 → TEAR_GEOM_ALT（垂直分量/其他几何候选回升）
- G-KS-STRAT 败 → TEAR_MIXED
- 仅 G-CTRL-SAME 败 → 对照失效，全部判决不可解释，形式判决 CTRL_FAIL

## 禁止事项

- 禁机制级「阈值」引用（P4396 TAU_DESCRIPTIVE_TIE 纪律延续）
- 禁 ks[wrong] 口径
- S 表一律 registered，禁升级主结论（P4224 教训）
