# P6S_HEAD_READ_PREREG_v1

Phase 3928 — P6s 空位 read 伴随性的 head 级分布（描述性，P6k×P6n 解耦后）：哪些 head 贡献 L32-36 的 34-44× 空位 attention 聚集。

## 背景
- P6k（3918）：L32-36 答案位对空位 span 的 attention mass=事实位基线 34-44×（mean-head，p≈0）；P6n（3921）：该 read 因果惰性（伴随性）。
- 未决：read 是少数 head 的特化行为还是分布式背景？L32 与 L36 的 head 集是否稳定？

## 设计（纯描述，无新协议）
- 复用 p6k 全套（build_rows 320 行 5 臂 / spans_for_row / forward_attn_fixed 全局宽度版），捕获 L32/L36 per-head 答案位 attention（n, 32, width）。
- 每 head 指标：ratio_h = cond span mass / 事实位 per-token mass（STD/BLANK 两臂，L32/L36）；per-head 置换 p（同长 span 问句区随机放置，N=300，seed 39281）。
- INV 臂对照：同 head 的 read 消失量（STD ratio_h − INV ratio_h）。

## 固定的描述性口径（跑前定，不设二分判决）
1. read-head 定义：ratio_h ≥ 3 且 p<0.01——报告每臂每层的 head 数与编号。
2. 集中度：head ratio 分布的参与率（PR = (Σr)²/Σr²，等效 head 数）——PR<8 记「少数 head 特化」，PR>16 记「分布式」。
3. 层间稳定性：L32 与 L36 read-head 集的 Jaccard。
4. INV 消失谱：消失量（STD−INV）top-5 head 是否与 read-head top-5 重合。

## 意义
- 若少数 head 特化且 L32/L36 稳定 → 空位 read 有结构性载体（为后续 head 级因果 knockout 提供明确靶点，接 P6n 伴随性：knockout 预期无害=伴随性的头级确认）。
- 若分布式 → read 更像层级广播背景活动，head 级因果无靶点。
