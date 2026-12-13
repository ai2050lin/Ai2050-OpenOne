# P4023 PREREG v1 — 跨模型帧条件化验证（P4020 材料真盲重测）

登记时间：2026-12-12 09:44。Phase 号：4023。
材料 = tests/glm5/result/p4020_cone_src/materials.json
（sha256 8e1a1e92736cef8b）。**该材料在 qwen3-14B / gemma-3-4b-it
上从未前向——本轮对两模型为真盲**（GLM 上已开封，GLM 侧结果
P4020 已结案，不重跑）。

## 1. 科学问题

1. 帧条件化（P4022：Δ 帧间重建、帧内类结构稳定）是否跨模型成立？
2. 表述敏感性（同实体跨模板位移 / 锥角之比）是否随规模/架构变化？
   （P4018 假说：gemma 锥 39.4° 偏宽 ↔ 小模型表述敏感性更强）

## 2. 协议

- 模型串行（GPU 一次一个）：qwen3-14B（kv_bf_qwen14，40 层，
  主层 L34=0.85）→ gemma-3-4b-it（kv_bf_gemma3，34 层，主层 L29
  =0.853，sandwich 流 + parity 绊线继承）。
- 分析口径与 P4020 逐位一致：Δ(T1/T2/T3)、锥角（T1 类内跨实体）、
  noise 底（同实体跨模板）、G-C1/G-C2 同定义复算（**descriptive
  对比，不改判 P4020 判决**）。
- 输出：三模型（GLM 4020 已有 + qwen + gemma）对比表：
  cone_med / noise_med / noise:cone 比 / G-C1 方向 / G-C2 n_pos。

## 3. 预注册门

- **G-X1**（帧条件化普适）：qwen 与 gemma 的 noise_med 均 > 各自
  cone_med（与 GLM 同方向）。
- **G-X2**（表述敏感性规模效应）：noise:cone 比（gemma）>
  noise:cone 比（qwen）> noise:cone 比（GLM）→ 支持小模型表述
  敏感性更强；顺序不符 → 规模效应假说证伪，如实记。
- descriptive：三模型锥角/域 gap 对比（与 4012/4017/4018 数值自洽
  校验）。

## 4. 绊线与边界

- gemma parity 绊线继承（rel<2e-2）；qwen 无 parity 历史（引擎
  4017 冻结使用）。
- 单批材料（216 句、12 类、3 模板）；结论限定该材料族。
- qwen/gemma 的 P4020 式 G-C2（模板/实体/残差 SS 分解）同口径
  复算，descriptive。

## 5. 资源预算

串行两模型 ≈ 15-20 min。总 < 3 h。
