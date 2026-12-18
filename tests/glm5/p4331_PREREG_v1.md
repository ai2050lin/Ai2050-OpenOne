# P4331 PREREG v1 — 后缀 token 类型梯度网格（2026-12-16 16:50 冻结）

## 1. 科学问题

律 2 v3.1：src 写通路存活 ⇔ 类词占据句尾 token 位置（P4319/P4324/P4327 已测帧：
无后缀/算不算…呢/这种…呢/。/，/算…的是…/吗？/吧）。本相补齐**后缀 token 类型
梯度**：裸语气词（无标点）、类指名词、时态连接、体标记——检验「类词后跟任何
东西都换位」的完备性与跨模型梯度形态。

## 2. 新帧（冻结，{e}算{cls}+suffix，各 156 行，同 P4327 行构造）

- S3 `{e}算{cls}吗`（裸语气词，无问号——分离「语气词」与「问号」）
- S4 `{e}算{cls}呢`（同上）
- S5 `{e}算{cls}啊`（纯语气衬字）
- S6 `{e}算{cls}这种`（类指名词后缀）
- S7 `{e}算{cls}的时候`（时态/连接后缀）
- S8 `{e}算{cls}了`（体标记）

已测帧复用（零重采）：S0 无后缀（P4319 F1）、S1 `。`（P4327 H1）、S2 `，`
（P4327 H3）、`吗？`（H4）、`吧`（H5）——直接读 P4327 raw npz 汇入并表。

## 3. 臂与口径（逐字 P4327）

每帧 4 臂：src（U_src@末层，P19.source_subspaces）、f3（P22 U_F3）、self
（帧内 top3）、rand（SEED=4331）。flip=argmax==kd（valid=base argmax==ks）。

## 4. 判决门（预注册）

- **G1 规则完备性（qwen）**：全部 6 新帧 flip_src < 0.10 → **RULE_QWEN_HOLD**；
  任一 ≥ 0.10 → **RULE_QWEN_BREAK**（登记反例候选，需复核帧构造）。
- **G2 gemma 形态**：全部新帧 flip_src < 0.60 → **GEMMA_GRADIENT**（gemma 仍是
  梯度型，无帧存活）；任一 ≥ 0.60 → **GEMMA_SWITCH_PARTIAL**。
- 描述性（非门）：flip_src vs 后缀-类词 token 距离的 Spearman；per-frame
  self/rand 对照；与已测帧并表后的类型排序。

## 5. 边界登记

- 只测「算」系词框架（跨系词泛化不在本相）；后缀由 tokenizer 实际切分决定，
  记录每帧后缀 token 数与类型（登记在 report）。
- GPU 预算 ≈ 4-6 min/模型；串行（P4329 → P4330B → 本相）。
