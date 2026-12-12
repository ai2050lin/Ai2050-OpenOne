# P6AJ（3948）预注册 v1 — place 读出载体 head：因果必要性 + 与 P6s GAP-READ 的解离

## 查重
- 3943（P6z recheck）`per_head_fixed` 已给出 L32(+L36 合并读出) STD 臂逐头 subj/act/place 解码谱
  ——逐头描述性扫描**不重复**，本 Phase 直接复用其谱定集合（规则见下，自检锁定）。
- 3947（P6ai）：KO SPEC5={13,4,8,26,5} → 答案 logit **反升** +0.1371（SPECIFIC，rand5 带 −0.084~+0.026）。
- 3945/3946：巨模载体场切换；L32 五 head 与实体正交。
- 新颖性 = 因果层：place 载体集合 KO 是否**必要**（预期与 SPEC5 反号解离）。

## 集合（由 3943 report 程序化派生，规则预固定）
- **PLACE12** = 逐头 place NC 解码 acc ≥ 0.99 的 L32 head
  = {0,1,2,7,11,14,16,17,22,24,25,27}（全部 =1.0）
- **BOTTOM5** = place acc 升序前 5，平手取小 head 号 = {4,8,29,5,20}
- **SPEC5** = {13,4,8,26,5}（P6s GAP-READ = P6u SPEC5）；**BOOST2** = {8,26}（P6ai）
- 事实（3943 谱）：PLACE12∩SPEC5=∅，PLACE12∩BOOST2=∅。

## 材料/协议
- P6k 320 行（64 facts × 5 arms）；KO 臂跑全 320 行（与 3947 同口径可比），解码门用 STD 64 行。
- z 捕获：FIXED 布局 (nn,width,H,hd)，答案位 ap=width-1（3943 定案）；KO=p6u 协议 pre-o_proj 置零、全位置。
- 折：p6z.folds_strat（(s+a)-parity 分层）；NC 余弦解码（train-only 中心化）+ 1000 置换。
- 7 次前向（各 320 行轻捕获 LG+Z32）：NAT / KO-PLACE12 / KO-SPEC5 / KO-BOTTOM5 / 3×KO-RAND12
  （rand12 从 20 个非 PLACE12 head 抽，seeds 39481/39482/39483）。

## 判决门（跑前固定）
- **P1 载体必要性**：d_signed(KO-PLACE12)=mean(logit_ans−logit_ans_NAT)；
  < −0.05 且 < min(rand12) → `CAUSAL-NECESSARY`；> +0.05 且 > max(rand12) → `PARADOXICAL-BOOST`；
  否则 `NEUTRAL-SPARED`。
- **P2 解离**：d_place12 < d_spec5 − 0.05 → `CARRIER-DISSOCIATION`（place 载体因果必要、GAP-READ 头反号）；
  否则 `NO-DISSOCIATION`。附复现检查：|d_spec5 − 0.1371| ≤ 0.05 → `REPRO-OK`。
- **P3 焦点必要性**：KO-PLACE12 后全 32 head（含 12 个置零头）concat 的 STD place NC acc
  相对 NAT 全 32 acc（3943 锚 = 1.0）跌幅 ≥ 0.25 → `FOCAL-NECESSARY`；否则 `REDUNDANT`。
- **P4 反向对照**：|d_bottom5| ≤ 0.08（3947 rand5 带）→ `CLEAN-CONTROL`；否则 `UNEXPECTED-ROLE`。
- **P5（描述性，无新推断）**：3943 谱的 PLACE-GAP-DISJOINT 关系表 + 载体结构记录。

## 预期（备查）
若 place 载体头是答案提交的功能通路而 GAP-READ 头是伴随性结构活动（P6k/P6n/P6u 线），
则 P1=CAUSAL-NECESSARY、P2=CARRIER-DISSOCIATION、P3 视冗余度、P4=CLEAN-CONTROL。
若全为 NEUTRAL，则 place 读出在 L32 尚无单点因果载体 → 上移 L33/L36 找因果层。
