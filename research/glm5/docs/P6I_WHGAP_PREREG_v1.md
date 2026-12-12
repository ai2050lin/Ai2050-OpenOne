# P6I_WHGAP_PREREG_v1 (Phase 3915)

## 目的
3913 定案「疑问词 token 的隐藏状态全窗惰性（读=0 写=0）」后，条件化去向
二选一：H-gap（答案类型由问句句法空位承载，qword token 内容不需要）vs
H-token（需要 qword 词义 token 本身，惰性是因为信息早被路由）。

## 材料（复用 3904 B 线 64 facts）
- 每模式三句型：
  - STD：谁在{P}{A}？ / {S}在{P}干什么？ / {S}在哪里{A}？
  - BLANK：__在{P}{A}？ / {S}在{P}__？ / {S}在__{A}？（空位保留、qword 删除）
  - INV：在{P}{A}的是谁？ / {S}在{P}做的事是什么？ / {S}在{P}{A}的地点是哪里？
    （qword 后置）
- WHETHER 对照：STD「S是否在P{没有}A？」vs MA「S在P{没有}A吗？」
  （「吗」=句末助词，非疑问词 token；1/4 否定事实同 3904）。
- fewshot 同 3904 冻结版（标准句）。封闭集答案首 token 同 3904
  （WHO→4 主语 / WHAT→4 动作 / WHERE→4 地点 / WHETHER→是/否）。
- 规模：64×3×3 + 64×2 = 704 行，纯前向 last-position logits（无 patch）。

## 门（先固定后跑）
- FLOOR：STD 臂每模式 acc ≥0.85（任务理解底线）；<0.85 → FLOOR-WEAK。
  BLANK/INV 臂崩塌是测量目标（TOKEN 证据），不触发 FLOOR-WEAK。
- TYPE-KEEP(t) ⟺ acc_t(BLANK) ≥ acc_t(STD) − 0.10 且
  acc_t(INV) ≥ acc_t(STD) − 0.10。
- GAP-CARRIER ⟺ 三模式 TYPE-KEEP 全过（空位足以承载条件化）。
- TOKEN-CARRIER ⟺ 任一模式 BLANK acc ≤ chance+0.15 且 INV TYPE-KEEP
  （删除 qword token 即崩 → token 必需）。
- PATTERN-ONLY ⟺ BLANK 与 INV 都崩（条件化绑定具体句型，既非空位也非 token）。
- MIXED ⟺ 模式间分裂（记录每模式归属）。
- WHETHER 副判据：MA ≥ STD − 0.10 → 非 token 侧（「吗」承载）。

## 意义
GAP-CARRIER → 条件化去向定为句法空位/结构层（⑦句补全：结构承载，
token 仅触发器）；TOKEN-CARRIER → token 早窗路由假说复活（与 3904
键侧否定矛盾，需重审）；PATTERN-ONLY → 句型模板假说。

## 冻结与执行
- 脚本 tests/gpt5/p6i_whgap.py（freeze 后 .bak+sha256）；
  last-token 读出不受 P6h 宽度 bug 影响（右对齐 lg[:, -1]）。
- selftest（材料计数+封闭集完整性+chance 定义）→ smoke（8 facts 子集）
  → main（GPU 后台）。
