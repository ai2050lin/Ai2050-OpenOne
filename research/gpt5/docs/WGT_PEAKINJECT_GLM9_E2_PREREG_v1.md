# WGT_PEAKINJECT_GLM9_E2_PREREG_v1 — W2b：weight L24 注入峰完整判据正对照（Phase 3783）

## 背景与动机

W2（Phase 3782，run `routine-run-6rr8lbrw`）发现**表征峰 ≠ 注入峰**：weight 的表征峰在 L8（W1 投影 ρ=0.935），但 @L8 注入 T2 不过（Δgap 0.202 < 3×rand 0.125）；而报告级全层 sweep@+2σ 显示注入效力峰在 **L24–L28（Δgap 2.68@L24，为 L8 的 13 倍）**。

但该 sweep 线索只有**单一剂量（+2σ）、无随机方向对照、无 T3 符号对称翻转、无剂量响应**——按颜色线 B2/B3 教训（单剂量线索可被噪声/混杂伪装），不能直接作为 W3 跨模型的注入靶。本轮以完整判据校准该线索。

## 问题（Q1 主判 / Q2 次级）

- **Q1**：在预注册层位 **P(weight)=24** 上跑完整判据（T1 剂量响应 + T2 随机零分布 + T3 符号对称翻转），W2 sweep 峰是否为真实因果杠杆？
- **Q2**：weight@L26/L28 仅 T1 形状（峰形确认）；size@L20 T3 复测（W2 flip 0.25/0.20 未达 0.30 门，检验重现性）；size@L24 探测级。

## 材料

与 W1/W2 同源生成器（40 常识名词/预注册序位/同模板；MATERIAL_TAG=`unaided-wgt-peakinject.material.v1` 区分 case_id）。

- **B 档（方向重算，80 题）**：`The {attr} of a/an {noun} is`——抓末位残差全 40 层 fp16；方向构造与 W1 逐字同配方（derivation=奇序位 20 物体，high/low=derivation 中位数两侧各 10，d_l=normalize(mean(hi)−mean(lo))，sigma_l=derivation 投影标准差）。
- **A 档（注入靶，160 题）**：`Q: Is a/an {noun} {w1} or {w2}?\nA: {Art} {noun} is`（W1 强制二选一口径）。held-out=偶数序位，主判据只用 held-out（D17/D24）。

## 布局与臂表（R-MTH-37）

批 16 右对齐 pad（宽 ≤96）。先跑 B 档算方向/sigma，再按属性跑 A 档。注入=末位残差进入第 l 层之前加 delta（l=0 即嵌入后）。

| 属性 | dose（6 档 α∈{−4,−2,−1,1,2,4}） | rand（8 条解耦方向 × {±2}） | 小计 |
|---|---|---|---|
| weight | @L24、@L26、@L28 | @L24 | 34 |
| size | @L20、@L24 | @L20、@L24 | 44 |

共 **78 臂 + base**。无 sweep（峰层位已由 W2 测得）。每臂显式记录 (attr,layer,alpha,kind,di) 字段；analyse 断言 dose 层位集合==DOSE_LAYERS、rand 层位∈RAND_LAYERS 且含 di；臂差异断言（max|Δ|>1e-6）。技术门=roundtrip 全量逐位 + base 批与 dose(+2) 批 repeat 逐位相等。随机方向种子 sha256(RAND_SEED_TAG) 与材料解耦（R-MET-47/51）。

## 端点

- gap(row,arm)=max_logit(高档词 id 集)−max_logit(低档词 id 集)（W1 强制二选一口径）；Δgap=gap(arm)−gap(base)。
- flip(+2→高档)=held-out 低档物体中 winner 变高档词比例；flip(−2→低档) 对称。
- 退化守卫（R-MET-49）：sigma_l<1e-8 → 该层位强制 NOT-STEERABLE 并标 degenerate。

## 判决门（层位级）

- **T1 剂量响应**（每 dose 层位）：Spearman ρ(α 网格 7 点含 0, mean_ho Δgap)≥0.80。
- **T2 效应量**（限 rand 层位）：mean_ho Δgap(+2)≥max(0.30, 3×median|Δgap| rand@同层位 |α|=2)。
- **T3 符号对称**（限 rand 层位）：flip(+2→高档)≥0.30 且 flip(−2→低档)≥0.30（held-out）。
- 层位级判决只用**该层位自身**的 rand 对照（不跨层位借用零分布）。

## 主判决

- 层位级：DIRECTION-STEERABLE=T1∧T2∧T3；PARTIAL-STEERABLE=T1∧(T2∨T3)；否则 NOT-STEERABLE。
- 主判决按**主判层位** P(weight)=24、P(size)=20 合并（规则同 W2）；L26/L28 与 size@L24 为次级/探测，不入主判。
- 分支：
  - weight@L24 STEERABLE/PARTIAL → sweep 峰为真实杠杆，**W3 跨模型以 weight L24 / size L20 为注入靶**。
  - weight@L24 NOT（T1 过但 T2/T3 全败或 T1 败）→ sweep Δgap 为伪信号，**W3 靶改 size L20，weight 杠杆需另设计（如 L24 整值交换 E3-C 口径）**。
  - 可用性门：base 强制二选一 acc<0.60/属性 → BASELINE-WEAK。
- 报告级：weight@L24 实测 Δgap(+2) 与 W2 sweep 参考值 2.68 的一致性；V3 混杂（Δgap 与 rank 相关）；V4 base acc 与 W1 正式值 (0.9125/0.8375) 差>0.02 记 flag。

## 功效与预算

held-out n=20/属性（低档 10）：T3 flip 0.30↔二项单侧 p≈0.18，靠 T1/T2 联合门补（同 W2）。预算 GPU **估算 2400 s**（78 臂×80 行 + base + B 档；臂单价 24.6 s 由 W2 排练实测，**R-MTH-40 实测定标**），CAP=4000 s；排练实测若超估算 1.3× → 重冻结。

## 查重与边界

- 中心 method 键 `unaided-wgt-peakinject-glm9.v1` 应为 0；关键词「注入/幅度/重量/steering」复核，与 W2（dose@sweep-peak 不同口径）区分。
- Q6-B 排除边界同 W1/W2：其否证范围为行为级 log-prob 低秩分解，残差几何明文除外。
- E 级约束（D10）：本轮仍为 E2 干预（同模型），结论词上限「干预线索」；跨模型升格走 W3。

## 依赖

tests/glm5/kv_bf_glm9.py；tests/gpt5/c022_bounded_bf16_reader.py；tests/glm5/run_routine_test.py；tests/glm5/long_color_binding.py；本文件；WGT_INJECT_GLM9_E2_PREREG_v1.md（W2 数字引用）；WGT_AXIS_GLM9_E1_PREREG_v1.md。
