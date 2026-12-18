# P4387 PREREG v1 — GEMMA PUSH-THEN-DELTA（预测② 顺序实验）

冻结时间：2026-12-16 23:28。来源登记：THEORY_COMPOSITION_v3.55「可检验预测」
第 2 条（gemma 外加方向 vs 内容方向的可读性分野：同一行先纯推再叠 delta）。
装置核验：本线注入为读出态级加法（顺序可交换），「先推后叠」≡ 推+delta
联合态；实验问题改述为**共现竞争**：外加均匀方向端点与注入内容身份同时
在场时落点归属谁。GPU 极小（引擎 cls_logits_batch，~20s）。

## 1. 问题

P4384 定案 gemma「两种方向是不同对象」：外加均匀方向可读（MI_A 0.924）、
内容携带位移方向不可读（MI_B 3.5-15%）。本相检验两方向**共现**时的
竞争结局：

- H-DIR：外加方向主导（落点=推臂端点类）；
- H-CON：内容身份主导（落点=donor 内容类）；
- H-MIXED：竞争混合。

## 2. 装置与材料（逐字）

- 模型 gemma（kv_bf_gemma3）；材料=P4374 冻结 156 行 × 4 步；wrong 配对
  同 P4374（kd[wrong[i]]≠kd[i]）；λ_s=d0/ds（P4374 口径逐字）。
- 推臂：Hp_push = Hr ± γ·D0MED_REF·U_src[1]（U_src=P19.source_subspaces
  ('gemma',33) 冻结零重采；D0MED_REF=12283.86 P4380 冻结；γ=8 主 / 4 复核）。
  选轴 1 理由：P4380 gemma 轴 1 ±端点纯度 1.0（ax1+→类 1 动物、ax1−→类 0
  水果，P4380 report endpoint 表冻结引用）。
- 臂（5 臂 × 4 步 × 156 行）：
  pushP / pushM / delta_only（Hr+λ·D[wrong]）/ sumP（Hr+8·D0MED·U1+λ·D[wrong]）
  / sumM（Hr−8·D0MED·U1+λ·D[wrong]）。
- 读出：P19.cls_logits_batch（3 类词 token，P14.CLS_TOKEN1）→ am/logits；
  raw npz 先落盘后 verdict。

## 3. 五元组

1. **分母**：非歧义掩码行——sumS 臂（S=+端点类 1 / S=−端点类 0）中
   dc[i] ≠ 端点类的行；逐步 valid 掩码（P4342 base，同 P4374）先取交集。
2. **聚合层级**：行级二值 → 4 步直接池化（不做步内平均）。
3. **配对方式**：无配对差；比率统计量；门常量 0.60（新门，登记理由：与
   P4374 G_MAIN 同值，改写主导判定先例；点估计距门 <0.02 强制补 bootstrap
   CI）。**竞争判定用同一 0.60 门双向检验**：G-DIR 与 G-CON 可同时败、
   不可同时过（分母同、互斥事件合计 ≤1）。
4. **基线口径**：pushP/pushM 端点纯度（P4380 冻结复现锚）与 delta_only
   donor_hit（P4374 冻结复现锚）前置报告；sum 臂读数按与单臂同公式定义。
5. **命名-语义**：dirwin ≡ (am==端点类)；conwin ≡ (am==dc)；purity ≡
   全 valid 行 (am==端点类) 率（与 P4380 purity 同口径）；禁止别名。

## 4. 门与判决树（机械，γ=8 主）

- **G-DIR**：池化 dirwin（非歧义行）≥ 0.60 → DIRECTION_DOMINATES
- **G-CON**：池化 conwin（非歧义行）≥ 0.60 → CONTENT_DOMINATES
- 两者皆 <0.60 → CONTESTED_MIXED
- γ=4 sum 臂同口径输出为结构口径（登记非门）：类别一致 → 后缀 _STABLE；
  类别不一致 → 报告分歧（不改变 γ=8 判决）。

## 5. 锚

- **A1**：pushP/pushM γ=8 am 与 P4380 raw_gemma `{si}:ax1{±}_g8_am` 位级
  dev=0（valid 行）。
- **A2**：delta_only am 与 P4374 raw_gemma `{si}:wrong_c1_am` 位级 dev=0。
- **A3**：d0_med 重算 vs D0MED_REF 相对偏差 <1%（P4380 trap-3 同款）。

## 6. 结构口径最低配置

raw npz（5 臂 am/logits 全落盘先于 verdict）；逐步全表（4 步 × 5 臂 ×
{dirwin, conwin, purity, donor_hit, n}）；γ=4 全表；dc×臂边际表；
sum 臂扰动范数分布（push 分量与 delta 分量范数比登记）。

## 7. 探索性登记（非门）

- sum 臂端点纯度 vs push 臂纯度之差（内容 delta 是否稀释方向确定性）；
- 歧义行（dc==端点类）单列表述，不进任何门。
- qwen 同装置描述性输出（qwen 外加方向同样可读 MI_A 0.762；登记非门）。
