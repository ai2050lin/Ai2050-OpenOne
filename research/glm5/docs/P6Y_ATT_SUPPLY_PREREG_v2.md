# P6Y_ATT_SUPPLY_PREREG_v2

Phase 3934 — P6y attention 过冲恢复的上下文供能源（v2，修订 v1 设计错误）。

## v1 设计错误（冻结前修订，v1 未执行）
- v1 假设 fewshot 含 query 同类实体（G1=same-class fewshot 实体）——**实际 FEWSHOT 恒为香蕉/沙发（水果/家具）4 例固定前缀**，对 16 类中 14 类 G1 为空集，ρ 无定义。v2 改为位置组分解+NOFEWS 因果臂，PERM/BLANK 臂废弃。

## 背景
- P6v：拔河结构（attention 过冲恢复 supp_AA 负 / MLP 压制 supp_AM 正）；P6p：g_self=+0.069A/+0.028B（词内自增益，供能候选=自身）；P6q：晚窗爬升=恢复。未决：attention 恢复从上下文**哪些位置**读出——query 实体自身 token（自环）还是 fewshot 内容场。

## 设计（A/B 双词表，TRUE_L1 64 行，复用 P6x 材料/口径）
- **三材料臂**：FULL（自然 prompt）、NOFEWS（仅 query：'{e}是一种{cat}吗？答：'）、ISO0（实体词独跑，参照）。
- **Phase A 位置组分解（FULL，描述性）**：手工 GQA 概率（p6k 机件推广），query 实体 span 行作为 query 位置，blocks {4,8,12} 全 head。位置组：G_self=query 实体 span；G_class=query 类 token；G_qtpl=query 模板其余；G_few_ent=香蕉/沙发 token（offset mapping）；G_few_tpl=FEWSHOT 其余。指标：各组质量份额（行内归一，注意力行和=1 门）。判决 V1：**SELF-DOMINANT**（G_self 份额 ≥0.5 在 ≥2 块）/ **FEWSHOT-DOMINANT**（fewshot 两组合计 ≥0.5 在 ≥2 块）/ **MIXED**。head 级 top-5 自环 head 与 P6s read 五 head {13,4,8,26,5} 重叠作描述注记。
- **Phase B NOFEWS 因果（supp 口径）**：NOFEWS vs FULL 的 supp(r_iso0−r_full) 全块 AM 剖面（复用 P6x forward_cap）。Δsupp(b)=supp_NOFEWS(b)−supp_FULL(b)。判决 V2：**FEWSHOT-INERT**（|Δsupp|<0.02 于 L4/8/12 全部——拔河完全居于 probe 场）；**FEWSHOT-SUPP-SOURCE**（Δsupp≤−0.03 于 L4 或 L8——fewshot 承载压制）；**FEWSHOT-RESTORE-SOURCE**（Δsupp≥+0.03 于 L4 或 L8——fewshot 供恢复）；其余 **PARTIAL**。
- V1/V2 独立判决，A/B 双词表分别报告；诚实注记：NOFEWS 若 supp≈0 则恢复量本身消失，V2 语义=「压制/恢复对的场归属」非「恢复供能源」，以 Phase A 为供能主判决。

## 纪律
- 全局固定 pad；BPE 跨字合并 span 口径（P6k 前缀编码法推广到 NOFEWS）；注意力行和=1（±1e-4）+状态捕获门 std>0/范数>5；块集/门 0.5、0.02、0.03 跑前固定；seed=39341 仅用于 NOFEWS 无随机项（留档）；GPU 后台+stdout 落 .txt。
