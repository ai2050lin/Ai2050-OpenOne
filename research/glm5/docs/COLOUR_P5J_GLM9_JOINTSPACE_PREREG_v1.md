# COLOUR_P5J_GLM9_JOINTSPACE_PREREG_v1

Phase 3871。绑定深度调制律（3869）的直接预言检验。

## 背景

P5h（3869）：两对象检索（问 n2）floor=1.0 但边际 color 子空间七窗无承载
（max flip 0.095）。调制律预言：承载方向按 (noun2, c2) **联合构型**组织，
边际子空间不可达；**按联合类构造子空间应恢复承载**。

## 材料与协议（冻结）

- 材料 = P5h 主跑同一材料（gen_twoobj, seed 38681, N=200, zero-shot），
  保证与 P5h 阴性结果直接可比。
- Stage 0 行为地板（11 色词元 argmax）≥ 0.8 才进入 E2（预期 1.0）。
- 窗 {20, 24, 28, 32, 36, 38}；dose 1.0；评分 = P3m 同构（Δmargin 中位数 +
  flip 率，11 色词元）。
- 四臂（同窗、同 delta 投影协议）：
  1. **joint16**：联合类 = (noun2, c2) 组合 id；质心 SVD top-**16** 维
     （本地 joint_space，与 colour_space 同构数学、r 可配）。
  2. **marg10**：边际 color 类（r=10，colour_space 原样）——阴性锚
     （应复现 P5h absent）。
  3. **noun9**：noun2 类（r=9）——检验 noun 维是否单独承载。
  4. **rand16**：随机 16 维正交子空间（seed 38711）——平凡扰动对照。
- 记录 delta 捕获率：‖V Vᵀ Δ‖/‖Δ‖（每臂每窗）。

## 判决门（冻结）

- **JOINT-CARRIER-RECOVERED**：floor ≥ 0.8 且 joint16 max flip ≥ 0.5 且
  marg10 max flip < 0.1 → 调制律预言证实：承载按联合构型组织。
- **JOINT-CARRIER-PARTIAL**：joint16 max flip ∈ [0.1, 0.5) → 部分恢复，
  联合构型是承载的一部分（如实并列，须继续解剖）。
- **JOINT-ABSENT**：joint16 max flip < 0.1 → 调制律预言受挫：联合类质心差
  也不是承载方向——组织方式候选转向句法位置/序列结构编码。
- **MARGINAL-CONFOUND**：marg10 max flip ≥ 0.5 → 与 P5h 矛盾，先查材料/
  机器复现性，本轮判决不进理论账本。
- rand16 任何窗 flip ≥ 0.5 → 平凡扰动混淆，全部臂结果作废重审。

## 硬伤预登记

①联合类 ~190 个、每类平均 ~1 行——质心=单点，联合子空间接近「样本 delta
的 16 维主成分」，与逐行 delta patch（P3l 绝缘判例）的差异要如实报告捕获率；
②r=16 与 marg r=10 不等维——rand16 对照控制维数效应；③单块单点 patch
（跨块协同未排除，与既有判例一致）。
