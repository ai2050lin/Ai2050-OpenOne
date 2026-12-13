# P4018 PREREG v1 — gemma-3-4b-it T3 跨模型第三次真盲考试（规模/架构族效应）

登记时间：2026-12-12 08:54。Phase 号：4018（memo_phase.py 取号）。

## 1. 科学问题与背景

P4012（GLM4-9B 扩域考试）与 P4017（Qwen3-14B 真盲复考）确立了复合律 T3
在两个模型族（40 层级、9B/14B 规模）上的可复现性：域结构算子
（G-T3c）、实体锥（G-T3d）、可加修正（G-T3b）与主判据（G-T3a）。
本轮在第三个模型族 gemma-3-4b-it 上以**同一批冻结材料、同一套门限、
同一套判决规则**重复考试。gemma-3-4b-it 是：

- **规模下限检验**：4B < 9B/14B。若复合律随规模消失，gemma 是最可能
  首先失效的点。
- **架构族检验**：gemma3 = sandwich norm（attn/MLP 输出均先 norm 后加
  残差）+ gelu_pytorch_tanh + q/k per-head RMSNorm + 混合滑窗注意力 +
  tied head。与 GLM/Qwen 族差异最大。
- **γ 谱已知 OOD 成员**（P3970：带外模型，c₁<0，无 L38 阈值放大器；
  γ=−0.680）。复合律若与放大器机制耦合，gemma 应表现出差异；若复合律
  是残差流几何的普遍组织方式，gemma 应保留。

真盲性：materials.json（sha256 fb988ea0d53f830f，P4012 冻结）在
gemma-3-4b-it 上从未前向，lock 臂实体/属性在 main 前零暴露。

## 2. 模型与协议快照

- 模型：`models/hf/gemma-3-4b-it` 本地 bf16 权重（Gemma3ForConditionalGeneration
  4B，text 34 层，hidden 2560，GQA 8/4，head_dim 256，tied lm_head）。
- 引擎：`tests/glm5/kv_bf_gemma3.py`（P3970 冻结引擎，接口一致）。
- 前向流（手工 sandwich，预注册声明以绝后患）：
  `pp = xb + post_attention_layernorm(o_proj(attn_out))`；
  `h = pre_feedforward_layernorm(pp)`；`hh = gelu_tanh(gate(h))*up(h)`；
  `out = pp + post_feedforward_layernorm(down(hh))`。
  块输出残差流 `out` 为捕获口径（与 Qwen/GLM 的 hs[l] 残差流位置对应）。
- 读出位置：右对齐，R1 = width−2（句尾词元），R2 = width−3。
- **无 BOS 协议**：`add_special_tokens=False`，与 P4012/P4017 逐字一致。
  理由：T3 考试对象是句尾 Δ 差分与算子几何，跨模型比较要求材料与
  读出协议逐字一致；BOS 影响绝对激活位（P3971 首内容位），不进入
  Δ 结构假设。与放大器线 BOS 带内协议的差异为协议分工，不构成冲突。
- tokenizer 差异登记（gemma scope，区别于 P4017 qwen scope）：
  g 词 服装=1 / 家电=2 / 乐器=2 token；c/e 词多数多 token。
  Δ 差分协议只依赖句尾词元结构（tail 检查 0 违例），不依赖单 token
  实体词。GD5 descriptive 读出取 g 首 token（多 token g 登记）。
- 主读出层：**L29**（34×0.853 ≈ GLM/Qwen 的 L34/40 比例）。
  全层 layer_profile 为 descriptive（层选失败 vs 结构不存在的甄别依据）。

## 3. 材料与臂

材料 = `tests/glm5/result/p4012_t3_expand/materials.json`
（sha256 fb988ea0d53f830f）。276 句：E 实体句 48、DL/D is-a 改写、
A/AL 属性句、PSEUDO_ISA 伪关系臂、L/AC 句。fit/lock 实体 24/24，
每类 2+2；3 域 × 4 类。

## 4. 预注册判决门（冻结，全部继承 P4017）

- **G-T3a**（主）：lock 全臂 μ_cos(C1u) ≥ 0.40 且相对最佳基线
  （B0/B2/B3 取 max）gap ≥ 0.10。
- **G-T3b**：attr 域 M1 可加修正（C1u 类+词设计）− C1_single ≥ 0.03。
- **G-T3c**：算子空间域结构——across 域中位夹角 − within 域中位夹角
  ≥ 5.0°，且行置换 p < 0.05（2000 次，**仅行置换**，继承 P4014 教训）。
- **G-T3d**：类内跨实体 isa 锥中位夹角 ∈ [20°, 45°]。
- 判决：4 门全过 = T3_PASS；仅 G-T3a 过 = T3_PARTIAL；否则 T3_FAIL。

## 5. 替代解释与反例预案

- 「μ_cos 低是层数比例换算错」→ layer_profile 峰值层显著偏离 L29 时
  记层选失败分支，不据此翻门。
- 「gemma 词元粒度更碎导致 Δ 结构不同」→ tail 结构检查已过（0 违例）；
  若 FAIL，报告按 isa/attr 分域，定位差异来源。
- 「sandwich norm 实现错误」→ smoke 内置引擎对照绊线：1 句手工流
  logits vs Gemma3TextModel 官方 forward，rel err < 2e-2（bf16）。
- gemma 是 OOD 成员，任何 PASS 都不能外推为「与放大器机制无关」——
  只能记「复合律在第三个架构族保留/消失」，机制耦合问题另行检验。

## 6. 失败动作

T3_FAIL：报告分域 μ_cos、layer profile、门逐项，定位失败门；
不追加调参重跑（门冻结）。T3_PARTIAL：同上，重点报 G-T3c/G-T3d
退化形态。PASS：进入规模效应三角对比（4B/9B/14B 三点）。

## 7. 资源预算

RTX 5080 16GB，GPU 空闲。估计 main ≈ 10–20 min（34 层、宽 2560，
276 句）。同一 GPU 一次一个模型，gemma 独占运行。超 3 小时须授权——
预估远低于此线，不触发。
