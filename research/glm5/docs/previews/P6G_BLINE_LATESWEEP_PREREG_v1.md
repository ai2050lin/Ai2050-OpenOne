# P6g（3913）预注册：B 线晚块干预扫描 L12-32——疑问词条件化读写位定位

## 查重回执
P6 B 线首战（3904，QWORD-KEYSIDE-NEGATIVE+CONTEXT-FREE，L2-8 早键侧否定）为唯一直接前置；晚块扫描无先例。本轮 = 3904 MEMO next「晚块干预」与 3908 排队⑤的执行。

## 背景与假设
- 3904：疑问词模式条件化不在 L2-8 键侧、不依赖早期语境加工（QCROSS follow 0.023<PLACEBO 0.219；QSELF 仅掉 0.8pp）——「去向未定」。
- H-LATE：条件化的读出在晚块（词类抑制后窗 L12-18 / 承载窗 L24-28 / 提交点 L32）。若 QSELF 晚块重置损伤 acc 或 QCROSS 晚块注入诱发跨模式跟随，则定位读写窗；若全程阴性，疑问词条件化既不走早键侧也不读晚块词位——「去向未定」加深（候选：head 输出侧/分布式，与 P5z 抑制分布化呼应）。

## 协议
- 材料：3904 冻结材料原样（4×4×4 封闭集 256 行，地板 1.0）；机器复用 p6_bline（forward_capture + span/评分函数，RESET_BLOCKS 逐窗置单块）。
- 窗：W=(12, 18, 24, 28, 32)——覆盖词类抑制后窗、承载窗、提交点；每窗臂 QSELF（qword 位→自身裸嵌入）/ QCROSS（qword 位→配对疑问词裸嵌入）/ PLACEBO（动作 span→自身）。
- 指标：acc_self（QSELF 后 acc_own）、follow_cross / follow_pla（union argmax=注入模式期望填充词率，3904 同函数）、switch。
- 判决门（预注册）：
  - READ-L{w} ⟺ acc_nat − acc_self(w) ≥ 0.05（读出位）；WRITE-L{w} ⟺ follow_cross(w) ≥ 0.10 且 follow_cross − follow_pla ≥ 0.05（写入位，对照 3904 早窗 0.023）。
  - WRITE 集非空 → LATE-WRITE-LOCALIZED（列窗）；WRITE 全空 → QWORD-LATE-NULL；READ 集非空 → LATE-READ-LOCALIZED。
- 副产物：每窗 per-mode acc 分解入 report。

## 边界
- 单块重置窗（非区间）；裸嵌入注入（同 3904）；评分函数与 CAND/expectation 完全复用 3904 冻结定义。
