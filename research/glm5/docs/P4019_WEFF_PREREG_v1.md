# P4019 PREREG v1 — G-T3b 词效应机制解剖：幅度小 vs 方向正交 vs 收缩伪影

登记时间：2026-12-12 09:15。Phase 号：4019（memo_phase.py 取号）。
性质：**机制解剖（exploratory）**，GLM 参考模型单模型；材料已在 GLM 上开封
（P4012），非盲测——但下述门与判据仍预注册，防止叙事漂移。

## 1. 问题

G-T3b（attr 域可加词修正 M1 增益 ≥ 0.03）三模型全挂
（GLM 0.030 / Qwen 0.019 / gemma −0.050）。三个候选机制：

- **H-amp「幅度小」**：词效应存在但范数小，被类主效应淹没；
  M1 的自由度惩罚（12+24 列 vs 48 fit 行）吃掉小增益。
- **H-orth「嵌套识别不足」**：词完全嵌套于类（每词只属一类，
  如袖子/领子仅出现于上衣），「类+词」design 本就秩不足；
  词效应只能以**类内词对比**识别；(c,w) 联合算子（C1_single）
  携带超出「类+词对比」可表达范围的信息。
- **H-shrink「收缩伪影」**：ridge λ 过大压扁词项；λ→0 时 M1 反超。

## 2. 材料与采集

材料 = `tests/glm5/result/p4012_t3_expand/materials.json`
（fb988ea0d53f830f）。采集臂：E 24 句 + A 96 句 = 120 句，
GLM4-9B（models/hf/glm4-9b-chat-hf），全层捕获（40×120×4096 fp32
≈ 79 MB 落盘 result/，采一次多次分析协议），主层 L34（继承 P4012）。
模型快照、引擎（kv_bf_glm9）、右对齐 R1=width−2 口径均与 P4012 一致。

## 3. 分析定义

- Δ：d[e,w] = S[A|e|w] − S[E|e|c(e)]，96 个（L34）。
- 词对比：每类两词 {w1,w2}，we(e,c) = d[e,w1] − d[e,w2]（24 个）。
- 类效应参照：A_c_fit = 同类 fit 实体全部 Δ 的均值（2 实体 × 2 词）。
- 幅度 amp = ‖we‖ / mean(‖d[e,w1]‖, ‖d[e,w2]‖)。
- 方向 = angle(we, A_c_fit)。
- 词对比算子预测：wc_c = 同类 fit 实体 we 均值（每类 2 fit 实体，
  LOEO 留 1 预 1），预测留出实体 we 的 μ_cos。
- M1-λ 曲线：λ ∈ {1e-3,1e-2,…,1e5}，M1（class+word design）预测
  lock 48 Δ 的 μ_cos；对照 C1_single（P4012 口径 rows[0]）与
  C1_pairmean（同 (c,w) 两 fit 实体 Δ 均值，消除单实体噪声）。

## 4. 预注册门

- **G-W1**（词效应存在）：LOEO 词对比预测 μ_cos ≥ 0.30 且行置换
  p < 0.05（2000 次，置换类标签仅行内重排，继承 P4014 教训）。
- **G-W2**（机制二分，描述性）：中位 amp < 0.3 → 支持 H-amp；
  中位 amp ≥ 0.3 且 angle(we, A_c_fit) 中位 ≥ 60° → 支持 H-orth；
  中位 amp ≥ 0.3 且 angle < 60° → 词效应不小且与类效应共线。
- **G-W3**（收缩检验）：M1 gap(=μ_cos − C1_single μ_cos) 在 λ=1e-3
  端 > 0.03 → 收缩伪影证实；λ 全程 ≤ 0.03 且 C1_pairmean ≈ C1_single
  （差 < 0.02）→ 嵌套识别不足（H-orth）。
- 判决输出：三候选取一为主解释 + 两门数据支撑，如实记不确定分支。

## 5. 绊线与替代解释

- mu_cos 恒等绊线、置换 p ∈ [1/(N+1),1]、词嵌套断言（每 w 单 c）。
- 「词对比方向=属性词对的 unembedding 差平凡可解释」→ 对照：
  词对比算子 wc_c 与 unembedding 行差的 cos（descriptive 登记）。
- 「L34 层选偏差」→ 全层 profile descriptive（we 幅度/对齐逐层）。
- 单模型结论不外推跨模型族（gemma/qwen 不在本轮）。

## 6. 资源预算

GLM-9B 独占 GPU；前向 120 句 ≈ 2–4 min，分析 < 5 min。总 < 3 h，
无需授权。
