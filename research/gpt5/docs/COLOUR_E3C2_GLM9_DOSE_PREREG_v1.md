# COLOUR E3-C2 PREREG v1 — GLM4-9B 剂量放大单元交换（R-MET-49 再检验）

- **Phase**: 3779
- **Line**: 颜色线 / E3 收官第三边的 NULL 再检验
- **Parent**: E3-C（Phase 3778, run-sw0ig9sj）NOT-UNIT-STEERABLE（形态级）；R-MET-49 规定：剂量放大后 flip 仍零且 KL 达有效量级，方可升级为单元级排除。
- **Model**: GLM4-9B（原生 BF16，kv_bf_glm9 引擎，与 E3-R/W/E/C 同快照同口径）

## 动机

E3-C 提名信号真实（min-half eta² 峰 0.648@L0）但 32 单元整值交换全 10 层 flip=0，swapG KL 中位 0.001（对照 E3-E 方向注入 0.364，位移差 ≈300 倍）。R-MET-49 禁止把该 NULL 升级为单元级结论。本轮直接操作 R-MET-49 的两个再检验轴：**剂量放大**（k 倍位移）与**集合扩大**（top-256），并补测**读出窗层 L23/L24**（E3-C TOP10 未含，但 E3-R 定位读取端在此）。

## 问题

(Q1) 把 G⁺（每层 top-256，交叉拟合 min-half eta² 提名）的 down_proj 贡献交换放大 k∈{1,5,20,64} 倍后，首 token 是否翻转为供体色？剂量响应是否单调？
(Q2) 放大剂量的翻转是否单元集特异（同规模随机 top-256、同剂量 k=64 对照不翻转）？
(Q3) 读出窗层 L23/L24 的单元交换在放大剂量下是否产生翻转（GLM 读取端单元级检验）？

## 材料

复用 E3-W/E3-E/E3-C 同一 GLM 重分词 390 题（逐字节一致，冻结时新鲜重生成比对）。十一色 token 集、基线 win/rival（D15）、供体规则（同 frame 且 win(j)==rival(i) primary，380/390）与 E3-C 完全一致。

## 布局（两趟）

- **趟 1（提名）**：与 E3-C 相同的物名 span 池化激活抓取 (390,40,13696) 与交叉拟合 min-half eta²；G⁺(l)=每层 score top-**256**。
- **层集（固定 7 层，NLAYER=7）**：r0..r4 = 提名 score 总分 top-5（在非 {23,24} 层中选，避免重复）；r5=L23、r6=L24（E3-R 读出窗，强制入集）。
- **趟 2（确认）**：整宽并行 **45 臂** = base、sham@0、zero@peak + 每层 6 臂：
  - `swapG-k1/k5/k20/k64`（G⁺ top-256 交换，剂量倍率 k）
  - `swapR-k1`、`swapR-k64`（随机 top-256 对照，层级固定种子排除 G⁺，同剂量）
  - 注入 = 层 l MLP down_proj 输出后残差、物名 span：dv = **k**·down[:,G⁺]·(a_供体−a_自身)（bf16 截断）。
- k=1 臂与 E3-C 生理剂量完全等价（集合 32→256 是唯一差异），构成剂量响应曲线的基点。

## 臂清单（冻结）

`base；sham@0；zero@peak；{r0..r6}×{swapG-k1,swapG-k5,swapG-k20,swapG-k64,swapR-k1,swapR-k64}`，共 3+7×6=45 臂。

## 终点

行为终点（硬判据）：首 token ∈ 供体 win 色集（flip）；全词表 KL(基线‖臂)；交叉率；非色词首 token 率。剂量终点：各层各 k 的 KL 中位。行为地板 0.3333（D4）。判据优先级 预测>剖面>点陈述（D24）。

## 技术门（同 E3-C 口径）

roundtrip 390/390；末批重复前向位级；跨趟基线 top 一致 390/390；sham KL ≤0.02；zero@peak 与 base 首 token 一致率=1 且 KL ≤0.01；基线色词率 ≥0.50。任一不过记 TECH-FAIL，不作科学判定。

## 统计与判决树（预注册）

- 行级 flip 在对象级自助（2000 次，family 配对）内聚；每层每臂报 mean/95%CI/双侧 p（R-MET-50）。
- **主判**：d64(r) = bootstat(flip(swapG-k64,r) − flip(swapR-k64,r))，BH(α=.05) 跨 ≤7 层（R-MET-50 双侧）。
- **剂量有效性门（R-MET-49 操作化）**：dose_effective = max_r median KL(swapG-k64, 有效行) ≥ **0.05**（E3-E 有效注入 KL 0.364 的 ~1/7）。
- 判决（顺序）：
  1. TECH-FAIL —— 技术门。
  2. BASELINE-WEAK —— 基线色词率 <0.50。
  3. **UNIT-STEERABLE-SUPRA** —— 存在层 flipG-k64 mean ≥0.10 且 d64 过 BH，且该层 ∈ r0..r4（提名层）：放大剂量下单元级定向成立；生理剂量（k=1）不足是既证事实，结论必报双剂量对照。
  4. **READOUT-UNIT-EDGE** —— 仅 r5/r6（L23/L24）过上述门：读出窗单元级线索（E2 级用词，D10）。
  5. **PERTURBATION-DRIVEN（线索）** —— flipG-k64 ≥0.10 但 d64 不过 BH（或 flipR-k64 同量级）：扰动驱动非单元特异。
  6. **UNIT-LEVEL-EXCLUDED** —— 全部层 flipG-k64 <0.10 **且** dose_effective 成立：按 R-MET-49 升级为单元级排除（top-256 集合 + 64× 位移下物名位置 MLP 单元交换不足以定向改写），排除集条目升级 E-11。
  7. **DOSE-CEILING** —— flipG-k64 <0.10 且 dose_effective 不成立（k=64 位移仍被稀释）：维持形态级排除，记录剂量天花板；本轮不给单元级结论。
- 副判（剖面，不进判决）：剂量单调性（flip vs log2 k 的 Spearman ρ，逐层）；k=1 vs k=64 的 KL 表；交叉率（阈值 0.02）；非色词率。
- **high_perturb 降级**：UNIT-STEERABLE-SUPRA / READOUT-UNIT-EDGE 判决若 KL(swapG-k64) 中位 >5.0（E3-C 阈值），降级为「放大剂量扰动不可分」，不作单元级成立结论。

## 排除集与规则联动

- 判决 6 → 排除集 E-11 升级为单元级（限定「物名位置 MLP 单元、top-256、k=64 位移」形态），R-MET-49 再检验闭环。
- 判决 3/4 → E-11 保持形态级，颜色输出端 GLM 单元级补齐（E2 用词）。
- 判决 7 → E-11 不变，R-MET-49 附剂量天花板数值。

## 功效

对象级 n≈195（family 配对减半），组内自助 d=0.20（drop_d 阈），α=.10 双侧 → power≈1.0（tools/power_analysis 三栏）；MDE flip≈0.17（报 D23）。k=64 vs k=1 的 KL 对照单独报告（R-MET-49）。

## 冻结与执行

脚本 `tests/gpt5/unaided_colour_e3c2_glm9_units_dose.py`（由 e3c 脚本派生，工门/引擎/材料管线逐字节复用）。流程：selftest（六场景合成）→ 中心查重 → freeze（材料逐字节比对）→ smoke → rehearsal → launch → readback → 判决。CAP 5400s（E3-C 23 臂 569s，45 臂预计 <1400s）。
