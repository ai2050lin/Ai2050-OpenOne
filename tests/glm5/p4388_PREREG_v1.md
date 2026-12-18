# P4388 PREREG v1 — WEAK ATTRACTOR SHARE REGRESSION（预测③，零 GPU）

**v1.1 修订（2026-12-16 23:36）**：锚 A2 勘误——P4380 hist 为 **valid 行**
口径（hist.sum()==n_valid，非 156；实测 step1 ax2+_g8 hist=[24,60,56]
sum=140 == bincount(am[valid])）。A2 修正为：hist == bincount(am[valid])
且 hist.sum()==n_valid（逐臂逐步）。**锚 A1 勘误**——P4380 purity 冻结
口径=逐步 majority 份额均值（每步取 bincount(am[valid]).max()/n_valid
再跨步平均，majority 可跨步变化；P4383 [动,动,家,家] 即此），非固定
端点类池化率；A1 修正为逐同口径重算比对。 outcome y（固定端点类）为
本相注册定义不变，与 purity 口径差异随行披露。门零改动。

冻结时间：2026-12-16 23:32。来源登记：THEORY_COMPOSITION_v3.55「可检验预测」
第 3 条（弱吸引子份额 vs 句分布特征回归，零 GPU，P4380 hist+句元数据）。

## 1. 问题

P4383 定案弱吸引子谱系：qwen 轴 2 =漂移性弱吸引子（g8 majority 份额
0.40-0.58、跨步变化）、gemma ax0+ =稳定混合态（0.69 恒定）。本相检验
弱吸引子份额是否由**句分布特征**解释（H-STRUCT），还是句级不可预测的
漂移/混合（H-UNRESOLVED）。

## 2. 装置与材料（逐字）

- 弱吸引子臂（P4380 raw 冻结零重跑）：qwen `ax2+_g8`（端点=类 1，
  purity 0.4581）、`ax2-_g8`（端点=类 0，purity 0.5743）；gemma
  `ax0+_g8`（端点=类 0，purity 0.6989）。g4 臂作次级（同统计非门）。
- 行级 outcome：y[i,s] = 1[am[i,s] == 端点类]（P4380 raw am）。
- valid[i] = argmax(base_s[i])==ks[i]（P4342 base npz = 3 类词 logits，
  f32）。
- 句分布特征（行级，逐步）：
  - c_base[i,s] = Hr_s[i] @ U_src[ax]（基态沿该弱轴带符号坐标；U_src
    P19.source_subspaces 冻结；Hr P4338 states f64）；
  - bmargin[i,s] = lg_base[i, ks] − max(lg_base[i, 其余两类])（基线类词
    margin，P4357 教训=基线水平前置报告：逐步分布落盘）；
  - ks 有向类对（3 水平，分类）。
  - entity（26 水平）：仅探索性逐实体端点率表，不进门。
- 剂量恒定登记：推臂扰动 = γ·D0MED·U（行级无范数变异），无范数混杂。

## 3. 五元组

1. **分母**：逐步 valid 掩码行，4 步直接池化。
2. **聚合层级**：行级 y 与特征 → 池化 Spearman / 分组率 → 门。
3. **配对方式**：无配对差；Spearman（rankdata tie 平均）；分组率
   max−min gap；门常量：|ρ|≥0.20（新门，登记理由：P4375 几何特征
   排除带 |ρ|<0.35 噪声语境下 0.20 为可解释下界）、KS gap≥0.25；
   p<0.05（2000 次置换，seed 4388）；全部 ρ 强制 bootstrap CI（2000 次）。
4. **基线口径**：bmargin 即基线量（无干预增量）；y 为 P4380 冻结 am
   的确定性读数，无跨臂增量。
5. **命名-语义**：y ≡ 端点命中率；c_base ≡ 带符号基态轴坐标；
   bmargin ≡ 基线类词 margin；禁止别名。

## 4. 门与判决树（机械，g8 主臂逐臂判定）

- **G-CBASE**：|ρ(c_base, y)| ≥ 0.20 且置换 p<0.05 → BASE_COORD。
- **G-BMARGIN**：同口径 bmargin → BASE_MARGIN。
- **G-KS**：逐 ks 端点率 max−min gap ≥ 0.25 且置换 p<0.05 → KSPAIR。
- 判决（每臂）：任一门过 → `WEAKATTR_SHARE_STRUCTURED`（附过门标签
  集合）；三门全败 → `WEAKATTR_SHARE_UNRESOLVED`。双模型三臂汇总：
  全部 UNRESOLVED → 汇总 UNRESOLVED；任一臂 STRUCTURED → 汇总
  STRUCTURED（逐臂标签随行）。

## 5. 锚

- **A1**：逐臂重算池化端点率 == P4380 report purity（容差 5e-4）。
- **A2**：P4380 hist 完整性——hist.sum()==156 且 hist ==
  bincount(am,minlength=3)（每臂每步）。

## 6. 结构口径最低配置

raw npz（行级 y/c_base/bmargin/ks/entity/valid 先落盘）；逐步全表
（每臂每步端点率/份额）；bmargin 基线分布前置；per-ks 表；per-entity
探索表；置换 null 摘要；logistic 回归系数表（次级：c_base+bmargin+
ks 哑变量，系数置换 p）；g4 次级全表。

## 7. 探索性登记（非门）

- 逐步份额漂移 vs 逐步 c_base 中位数漂移（n=4 描述，份额漂移解释力）；
- per-entity 端点率极差表；
- gemma ax0+ 恒定 0.69 与 qwen 漂移 0.40-0.58 的特征谱对比。
