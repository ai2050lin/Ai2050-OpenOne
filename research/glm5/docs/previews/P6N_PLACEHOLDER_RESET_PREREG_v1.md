# P6n 预注册：占位 token 晚窗重置因果（L32-36）——read 是否伴随性定案

## Phase 3921 · 背景与动机
- P6k（3918）：STD/BLANK L32-36 空位 attention read 34-44×（p≈0）；SOMEONE（有内容占位）read 消失（3.0×）但 acc 1.0；BOX（□）read 保持 17×。
- P6g（3913）：qword 位 L12-32 bare-embedding 重置全窗惰性（读=0 写=0）。
- 空白：L32-36（read 窗内）的空位/占位 token 内容因果未测。本实验定案「read 是否伴随性」并解答 SOMEONE read 消失之谜。

## 设计（3904 冻结机器 + P6k 材料）
- 材料：B 线 64 facts × WHO × 3 臂（STD qword「谁」/ BOX「□」/ SOMEONE「某人」）=192 行。
- 干预：bare-embedding 重置（3904 spec_q 语义：删上下文保留词形），窗 (32,)/(36,)/(32,34,36) 三窗：
  - COND-RESET：cond span（qword/占位）重置；
  - ACT-RESET（matched placebo）：动作 span 重置（P6g spec_placebo 语义）。
- 机器：B.forward_capture（packet 内自洽 pad）+ B.RESET_BLOCKS monkeypatch + restricted_acc。
- 臂总数：NAT 1 + 3 arm × 2 干预 × 3 窗 = 19 run。

## 判决门（先固定后跑）
- FLOOR-WEAK：任一 arm NAT acc < 0.85。
- STD-NULL-LATE：STD 臂 COND-RESET 三窗 drop<0.02 → qword 位 L32-36 惰性（P6g L12-32 扩展闭环）→ STD 空位 read=伴随性（与 P6g 写=0 自洽）。
- PLACEHOLDER-CARRIER：BOX 或 SOMEONE 臂 COND-RESET 联合窗 drop≥0.05（且 ACT-RESET placebo drop<0.02 过非特异对照）→ 占位 token 表示是功能源；SOMEONE read 消失之谜解答=「信息已内含于占位 token 表示，无需 attention read」。
- PLACEHOLDER-INERT：BOX+SOMEONE 臂 COND-RESET 全窗 drop<0.02 → 空位/占位表示全伴随性，答案信息在别处（read 消失非信息源转移）。
- MIXED：其它（报告各臂 drop）。
- ACT-RESET placebo 任窗 drop≥0.05 → PLACEBO-CONFOUND（动作 span 是功能位，重置协议失效，须换 placebo 重审）。

## 意义
- STD-NULL-LATE + PLACEHOLDER-CARRIER → 完整图景：STD 句空位 read 是伴随性「检查」，答案信息不在 qword（P6g）；SOMEONE 句答案信息在占位 token（有内容占位自足），attention read 不再需要——「read 消失」= 信息流结构变化的功能性结果。
- 全惰性 → 空位条件化的因果源收窄到早窗键侧/结构层（与 P6h L4 承载、3904 早键侧并联），晚窗 attention read 纯伴随。
- 若 CARRIER 且 SOMEONE 崩、BOX 不崩：占位内容（词义）本身即条件化载体——与 GAP-CARRIER（P6i BLANK 无 token 也 1.0）矛盾，须重审 P6i（BLANK 句信息必在别处）→ 实际上 BLANK 无 token 可重置，本实验不涉及其因果；矛盾不存在，BLANK 由结构层承载、SOMEONE 由占位内容承载可以并存（多路径）。

## 附注
- 复用：p6k.build_rows（filter 3 臂）/spans_for_row（正向 prompt-token 索引）+ p6g._candidate_maps
  + p6_bline.forward_capture/restricted_acc/CAND/RESET_BLOCKS，全 import 不复制。
- P6k cond span 为重叠口径（strict=False），BOX/STD/SOMEONE 的 cond span 均已验证 BPE 干净。
- L34 无 attention 捕获先例但为有效 block；窗联合 (32,34,36) 覆盖 read 全窗。
