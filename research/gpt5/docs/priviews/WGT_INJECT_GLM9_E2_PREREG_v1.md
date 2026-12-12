# W2 预注册：GLM4-9B 幅度方向注入（E2 干预）——Phase 3782

> 取号时间 2026-12-05 23:12（memo_phase）。父 Phase：W1（3781，AXIS-MONOTONE 两属性，run routine-run-zksk6hi1）。结论词上限：E2 干预只叫**线索**（D10），升格 E3 需跨模型迁移。

## 0 问题（Q1 主判）

W1 在 GLM4-9B 残差流测得重量/尺寸幅度轴（held-out ρ 0.914/0.935）。**沿该轴正向注入 α·σ·d 是否因果地把二选一行为推向高档词、反向注入推向低档词（剂量响应 + 符号对称 + 随机方向对照）？** 即幅度轴是行为因果通路（STEERABLE）还是只是可读指纹（NOT-STEERABLE，呼应「几何≠计算」四次先例）。

## 1 材料

复用 W1 材料文件同源生成器（MATERIAL_TAG=`unaided-wgt-inject.material.v1`，同 40 名词/预注册序位/同模板）：
- **B 档（方向重算，80 题）**：`The {attr} of a/an {noun} is`——抓末位残差全 40 层 fp16。方向构造与 W1 逐字同配方：derivation=奇序位（20 物体），high/low=derivation 内中位数两侧各 10，d_l=normalize(mean(high)−mean(low))。
- **A 档（注入靶，160 题）**：`Q: Is {art} {noun} {w1} or {w2}?\nA: {Art} {noun} is`。held-out=偶数序位 20 物体/属性，**主判据只用 held-out**（D17/D24）。
- α 单位：σ_proj(ℓ)=derivation 半投影沿 d_l 的标准差（在运行内由 B 档计算）。注入向量 = α·σ_proj·d_unit，加到**末位残差**进入第 ℓ 层之前（该位置正预测形容词）。

## 2 臂设计（R-MTH-37：臂字段显式 + 臂间差异断言）

每行（A 档，attr 属性行只接本属性臂）：
1. **base**（无注入，配对基线）；
2. **dose**：ℓ=L*(attr)（W1 配方选层），α∈{−4,−2,−1,+1,+2,+4}（6 臂）；
3. **sweep**：α=+2σ，ℓ∈{0..39} 全层（40 臂，报告级）；
4. **随机方向对照**：8 条单位高斯方向（种子 sha256("wgt-inject-random|not-"+MATERIAL_TAG)，与材料解耦，R-MET-47/51），ℓ=L*，α∈{−2,+2}（16 臂）——零分布。

每臂 62/属性行集 + base。技术门：roundtrip 全量逐位 + repeat 逐位相等（base 臂与 dose α=+2 臂各重复一次）。

## 3 终点

- **gap(row,arm)** = max_logit(高档词 id 集) − max_logit(低档词 id 集)（W1 强制二选一计分口径）；Δgap = gap(arm) − gap(base,row)。
- **flip(row,arm)** = 强制二选一胜者是否等于注入极性词。
- 退化守卫（R-MET-49）：σ_proj<1e-8 → 该属性强制 NOT-STEERABLE 并标 degenerate。

## 4 判据（每属性，全部只用 held-out 行）

- **T1 剂量响应**：Spearman ρ(α, mean_ho Δgap) ≥ 0.80（7 个 α 点含 0）。
- **T2 效应量**（α=+2σ，ℓ=L*）：mean_ho Δgap ≥ max(0.30 nat, 3×median|Δgap|随机臂@|α|=2)（零分布校准，R-MET-29）。
- **T3 符号对称翻转**：flip(α=+2σ→高档) 在 held-out 低档物体 ≥ 0.30 **且** flip(α=−2σ→低档) 在 held-out 高档物体 ≥ 0.30。
- **DIRECTION-STEERABLE** = T1∧T2∧T3；**PARTIAL-STEERABLE** = T1∧(T2∨T3)；否则 **NOT-STEERABLE**（该属性方向因果排除线索，W 线 E 集+1）。
- 合并：两属性 STEERABLE→主判 `DIRECTION-STEERABLE（两属性）`；恰一→`（单属性）`；有 PARTIAL 无 STEERABLE→`PARTIAL-STEERABLE`；否则 `NOT-STEERABLE`。
- 技术门败→TECH-FAIL。退化→退化属性 NOT-STEERABLE（如实记录）。

## 5 报告级

- V2 全层 sweep 剖面（每层 flip/Δgap@+2σ，D25）。
- V3 混杂：Δgap 与 rank 的相关（注入效应是否只是高档物体基线更高）；随机臂分布直方图参数。
- V4 行为端 base 复算与 W1 正式 run 的 acc 一致性断言（±0.02）。

## 6 权力/预算

held-out n=20/属性：T3 低档 n=10，flip 0.30 ↔ 二项 p≈0.18（单侧），配 T1/T2 联合门；T2 随机臂 16 条给零分布 95 分位。预算 GPU **6000 s**（2026-12-06 排练实测 ~24.6 s/臂 ×124 臂 ≈3300 s + B 档/base；v1 预算 1500 s 系低估，重冻结 CAP=6000，protocol_freeze1.json.bak 留档）。批 16，宽 ≤96。

## 7 备择

主假设 DIRECTION-STEERABLE（两属性）；备择一 单属性；备择二 PARTIAL-STEERABLE；备择三 NOT-STEERABLE（幅度轴=可读指纹非因果通路，「几何≠计算」第五例，E 集+1）；备择四 TECH-FAIL / 退化。

## 8 范围

单模型单快照（GLM4-9B BF16）、英文材料、E2 only——结论词上限「干预线索」，禁写「机制是」。升格路径：STEERABLE→W3 跨模型 Qwen3-4B（E3）。Q6-B 边界同 W1（残差几何不在其否证范围）。
