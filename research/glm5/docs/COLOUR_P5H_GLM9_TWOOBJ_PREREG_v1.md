# COLOUR_P5H_GLM9_TWOOBJ_PREREG_v1

Phase 3869。「来源-组织对应律」（3866 提出的泛化：信息来源类型决定读出组织
方式）的预测检验：**检索型任务第二实例**——两对象句式检索（答案 = 词位属性
值直接读出，但绑定结构更复杂：需先定位对象再取属性）。若三段层带重现
（存在构型承载窗），律获得第二检索型证据；若缺席，律受挫或两对象绑定改变
了组织方式。

## 冻结协议

- 模型：GLM-9B，bf16，kv_bf_glm9.Engine，no_grad。
- 材料（N=200，seed 38681）：
  prompt = "The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} {s2}
  {t2} object. Question: What color is the {n2}? Answer:"
  n∈P3n NOUNS（10 个 nonce 名词），c∈COLORS(11)，s∈SIZES(3)，t∈TEXTURES(2)；
  c1≠c2；n1≠n2。反事实 src：c2→cj（第三色，c3≠c1,c2）。ci=c2, cj=c3。
- **Stage 0 行为地板**：last position 对 11 色词元 argmax 准确率（==c2）。
  floor < 0.8 时自动切换 few-shot 前缀（3 个颜色示范行，数字行替换为颜色
  行，与测试行 noun/color 不重叠）重测一次；仍 <0.8 则如实判材料弱。
- **E2 主判**：窗扫描 {16,20,24,28,32,36,38}；子空间 = P3m colour_space
  同构（类 = ci 11 色）；D = V@(Hout_src − H_win[i])；dose 1.0；
  评分 flip（lg[cj]>lg[ci]）+ med Δmargin；承载起点 = flip 首达 ≥0.5。
- 对照：零分布 sd 由 flip 剖面分层报告（无 rand 臂——预算；判据用绝对
  flip 门槛，与 P3m/P5f 一致）。

## 判决门（冻结）

- **RETRIEVAL-CARRIER-PRESENT**：floor ≥ 0.8 且存在 flip ≥ 0.5 的窗
  → 检索型层带重现（第二实例），来源-组织对应律 +1；报告承载起点层。
- **RETRIEVAL-CARRIER-WEAK**：floor ≥ 0.8 且 max flip ∈ [0.1, 0.5)
  → 部分承载，如实并列。
- **RETRIEVAL-CARRIER-ABSENT**：floor ≥ 0.8 且全窗 flip < 0.1
  → 律受挫（或两对象绑定改变组织方式——须进一步解剖）。
- **MATERIAL-WEAK**：floor（含 few-shot 重试）< 0.8 → 材料弱，判决
  不进入理论账本，如实记录。

## 预算

地板 1 + 7 窗 × (capture 1 + patch 1) = 15 forward 组 × 200 行，
GPU ≈ 40 分钟。
