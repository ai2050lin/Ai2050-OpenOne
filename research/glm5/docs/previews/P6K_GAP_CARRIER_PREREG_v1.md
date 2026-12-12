# P6K_GAP_CARRIER_PREREG_v1 (Phase 3918)

## 目的
P6i 定案 BLANK 句（无疑问词 token）完全保持答案类型条件化。定位承载层：
- H1 ATT-STRUCTURE：答案位在承载窗对**空位句法位置**有特异 attention
  （STD 读 qword 位、BLANK 读 __ 位、INV 读句尾 qword 位）——条件化=
  attention 指向条件化位置（结构引导的读出路由）。
- H2 FORMAT 层：无空位位置 attention 特异，条件化在更深机制
  （位置模板/句法位置编码）。

## 材料（B 线 64 facts，WHO 模式）
- 5 臂 × 64 行 = 320 行：
  - STD「谁在{P}{A}？」（qword=主语位）
  - BLANK「__在{P}{A}？」（P6i 冻结，1.0）
  - INV「在{P}{A}的是谁？」（qword 后置）
  - BOX「□在{P}{A}？」（纯符号占位）
  - SOMEONE「某人在{P}{A}？」（有内容占位词）
- 每行捕获：L28/32/36 答案位 attention probs（manual GQA，全局宽度
  pad 修复版）+ last logits（WHO→4 主语封闭集 acc）。
- span 定义（offset mapping）：gap span（__/□/某人；cond span 用重叠
  口径——BPE 下「某人/他」与后字「在」合并（「人在」token），允许
  1 字符溢出并记录；__/□ 为单 token 干净边界）；qword span
  （STD/INV 的「谁」）、动作 span（事实句 A）、主语 span（事实句 S）
  用严格包含口径。

## 统计与门（先固定后跑）
- GATE=3.0（P5C 沿用）+ N_PERM=1000 span 位置随机化置换（在问句
  token 范围内移位 gap span 定义），逐层逐臂。
- **GAP-READ(arm, L)** ⟺ 答案位 attention 对 gap/qword span 的平均
  mass（heads 均值）≥ 3× 动作 span 每 token 平均 mass 且 p<0.01。
- **PLACEHOLDER-INVARIANT** ⟺ acc(BOX) ≥ acc(BLANK)−0.10 且
  acc(SOMEONE) ≥ acc(BLANK)−0.10。
- **ATT-STRUCTURE** ⟺ BLANK GAP-READ（任一 L）且 PLACEHOLDER-INVARIANT。
- **FORMAT-LAYER** ⟺ BLANK 全层 GAP-NOREAD 且 PLACEHOLDER-INVARIANT。
- **PLACEHOLDER-CONTENT** ⟺ 占位臂崩（acc<BLANK−0.10）——占位 token
  内容被读，须重审 P6i（记录哪臂崩）。
- 副指标：STD/BLANK/INV 的 qword/gap 位 mass 逐 head 分解（报告不进门）；
  三臂 gap 对应位置 mass 模式相关（head×层 向量 Pearson）。

## 意义
ATT-STRUCTURE → 综合⑦承载层初步定位：条件化=结构引导的 attention
读出路由（读「空位在哪」），下一步可做 attention 重路由因果干预。
FORMAT-LAYER → 条件化在位置模板层，attention 结构假说排除。

## 冻结与执行
- 脚本 tests/gpt5/p6k_gap_attention.py（freeze 后 .bak+sha256）；
  forward_attn_capture_fixed 本地实现（全局宽度，manual GQA scores
  复用 P5C 口径）。
- selftest（span 定位断言+mass 恒等 Σ=1+置换机器+acc 机器）→ smoke
  （8 facts×5 臂）→ main（320 行，GPU ~10-15 min）。
