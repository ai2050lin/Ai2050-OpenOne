### P4400 — GEMMA 双 regime 复制检验（REPLICATION_ABSENT_MODEL_SPECIFIC）

- 日期：2026-12-17 00:33 ｜ GPU：零（P4387 gemma+qwen raw 全复用） ｜ 判决：**REPLICATION_ABSENT_MODEL_SPECIFIC**
- PREREG：`tests/glm5/p4400_gemma_repl_PREREG_v1.md`（v1.1 锚口径勘误登记） ｜ 脚本：`tests/glm5/p4400_gemma_repl.py`
- 产物：`tests/glm5/result/p4400_gemma_repl/`（raw_dual+report_dual）

### 结论

P4394 v1.2 qwen 逃逸双 regime 在 gemma **完全不复制**：统一逃逸口径
（sumM_am ∉ {端点类, dc 类}）下 gemma sumM g8 逃逸 **0/624**、g4 逃逸
**0/624**（g4 非端点仅 4 行且全部落 dc=2=内容赢行）——gemma 方向全谱独占
无逃逸 regime、无竞争窗口。qwen 双 regime（早步 dc2 真空塌缩 0.2532 聚合
逃逸/step1 47 行）为 qwen 特异。只登记行为反差，不做「gemma 更强吸引子」
机制归因（开放）。

### 门

- G-REPL-ABSENT：g8 逃逸率 0.0000 ≤ 0.02 ✅（g4 0.0000 support）
- G-PUSH-DETERMINED：gemma pushM_g8 全步端点率 [1.0, 1.0, 1.0, 1.0] ✅
- G-SYM-PUSHP（双模型对称锚）：pushP_g8 在 dc==EP_P 行端点率 qwen 1.0 /
  gemma 1.0 全步 ✅——「push 单臂在内容=端点行上完全确定」为跨模型共通

### 锚（v1.1 勘误后全过）

A1 g8 非端点 0；A2a g4 非端点 4（勘察口径）/ A2b g4 统一逃逸 0；A3
pushM 全 1.0；A4 对称锚全 1.0。

### 方法学

- **锚口径混写勘误（v1.1）**：v1.0 A2 锚把「非端点」（勘察口径）与「统一
  逃逸」（门口径）混写，首跑 A2_ok=False 触发口径核查——4 行非端点全部
  落 dc=2，属内容赢非逃逸；v1.1 拆分 A2a/A2b 双口径锚。教训：锚与门必须
  同口径声明，双口径量须分别设锚
- 统一逃逸口径的跨模型推广：qwen「落类 0」=落第三态（端点 1、内容 dc2）；
  gemma 端点=0，同构推广为 am ∉ {端点, dc}——复制检验先统一口径再比数

### 理论接口

律 2 v3.18 ⑧‴++跨模型边界定案：逃逸双 regime（真空塌缩+晚步内容赢）与
竞争窗口（γ=4 峰）均为 qwen 特异；gemma 图景=方向全谱独占（sum 臂 100%
端点、内容 ≤1.4% P4387）+push 单臂完全确定。第三态逃逸的跨模型存在性
=模型属性非普适机制。与 P4392 DIRDOM_UNIFORM_NO_STRATIFY 一致闭合。
