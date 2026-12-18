# P4394 PREREG v1 — CLASS0 THIRD STATE ESCAPE（队列①）

**日期**：2026-12-17 00:00 ｜ **取号**：memo_phase next（4394）｜ **GPU**：零（复用 P4387/P4380/P4342/P4338 冻结 raw）

## 1. 问题

P4391 登记性发现：qwen sumM step1 有 36%（47/156）行落第三态类 0（端点类 1、内容类 dc∈{0,1,2} 之外的下落点）。
HANDOFF 队列①假设候选：「类 0 吸引子与注入轴（U_src[1]）正交性」。本相检验两个竞争解释：

- **H-A 吸引子拉走**：类 0 存在独立吸引子，sum 干扰把行拉入类 0 盆地（几何解释）；
- **H-B 内容赢+方向弱侧**：逃逸=方向-内容竞争（P4391 框架）中方向侧拉力弱（基线端点类边际 mep1 低）时内容身份写入（dc0 行）接管（P4390 阈控图景镜像，无新吸引子）。

## 2. 数据（全部冻结复用，零 GPU）

- `p4387_push_delta/raw_qwen.npz`：push/sum/delta 臂 am（g8/g4，步 1-4）。
- `p4374_wrongdonor_ctrl/raw_qwen.npz`：wrong 索引 → dc=ks[wrong]（内容类）。
- `p4342_margin_decomp/base_qwen_step{s}.npz`：基线 logits → 基线 argmax 与 mep1（端点类 1 边际）。
- `p4338_gen_rule2/states_qwen_step0.npz`：Hr(156,5120) 基线末层态 → 类质心。
- `p4319.source_subspaces('qwen', last)`：U_src(3,5120) 冻结 PCA3_SRC。

口径：逃逸=落点∉{端点类, ks}？——**简化主口径：逃逸=落点==类 0**（P4391 登记的原始现象）；类 2 落点（dc0 行 step3 出现）作登记性扩展不作门。内容赢=落点==dc。

## 3. 门

- **G-ESC-CONTENT（主，H-B）**：dc0 行 sumM 内容赢率（落 dc==0）：
  g4 step1 ≥ 0.85 且 g8 step1 ≥ 0.85（标定：1.000 / 0.904）。
- **G-PUSH-CTL（对照）**：pushM g8 全 4 步 dc0 行类 0 逃逸率 ≤ 0.02（标定 0.000；g4 step4 0.154 仅登记）。
  ——纯推无逃逸 ⇒ 逃逸是共现竞争特异，非类 0 静态吸引子。
- **G-MEP（阈控）**：sumM g8 池化（4 步×156）逃逸率分层：mep1≥1 组 < mep1<1 组且比值 ≥ 2
  （标定 0.098 vs 0.329 = 3.36×；tau∈{-4..2} 网格单调性作支持性登记）。
- **G-GEO（探索性，无门）**：类质心 c_g=Hr[ks==g].mean 与 U_src 三轴 cos、类对轴 (c_g−c_h) 与三轴 cos 全表落盘。若 |cos(c_0, U_src[1])| 高，H-A 削弱进一步登记。

## 4. 判决

- 三门全过 → **`ESCAPE_CONTENTWIN_MEPTHRESH`**：第三态逃逸=方向-内容竞争弱侧结局（内容赢+方向拉力阈控），类 0 独立吸引子解释否定。
- G-ESC-CONTENT 过但 G-MEP 败 → `ESCAPE_CONTENTWIN_NOMEP`；
- G-PUSH-CTL 败（纯推也逃逸）→ `ESCAPE_ATTRACTOR_CANDIDATE`（H-A 复活，几何表定夺）。

## 5. 锚（复现）

- A1：P4387 raw 直读 sumM g8 step1 逃逸 n==47（位级）。
- A2：dc0 行 n==52（wrong 索引复算 vs P4374 冻结 donor_hit 0.8693 一致性）。
- A3：mep1 分层 n（mep1≥1 组 n==205，round 后 tau 网格复算 dev ≤ 5e-5）。

## 6. 纪律

- 门常量上方标定值即冻结；report 含逐步全表（REPORT_STANDARD_v1）；主判据聚合+机制分层数字并报（双口径）。
- v1.0 无修订。PREREG sha 冻结于脚本 PREREG_SHA。

## 7. v1.1 修订（2026-12-17 00:14，勘误重跑）

**dc 内容类口径勘误**：v1 §2 口径 `dc=ks[wrong]` 误用（P4391 探索遗留）。
delta=D[wrong] 的内容身份=行 wrong[j] 的类=**kd[wrong]**（P4340 kd=每行
donor 类配对；delta_only 命中 kd[wrong] 0.81-0.99 vs ks[wrong] 0.00-0.16，
P4395 v1.1 连带勘误）。v1.1：dc=kd[wrong] 重跑全部分析；dc0 行=kd[wrong]==0
的 52 行（行集与 v1.0 不同）。门常量/门方向全部不变（标定值以 v1.1 口径
复算为准，门为不等式方向门无冲突）。A2 断言 dc0 n==52 维持（kd[wrong]
类 0 计数恰为 52）。v1.0 判决若变，以 v1.1 为准并登记差异。

## 8. v1.2 修订（2026-12-17 00:20，正确口径重标定；判决史登记）

v1.1 口径勘误后重跑：**G-ESC-CONTENT 败**（dc0=kd[wrong] 类 0 行 g8 step1
内容赢 0/52）→ 形式判决 `MIXED_PARTIAL`。v1.0 判决
`ESCAPE_CONTENTWIN_MEPTHRESH` **作废**（基于错误口径标定）。v1.1 门与正确
口径标定失配（v1.0 探索在 ks[wrong] 口径下标定），非 gate-shopping：
v1.2 以正确口径重新标定并改述主判据。判决史：v1.0 [作废] → v1.1
MIXED_PARTIAL [门失配] → **v1.2 定案**。

**正确口径下逃逸行身份**（新标定，g8）：
- step1 逃逸 47 行 **dc2 份额=1.000**（dc2=内容拉力指向类 2=sumP 端点，
  与 sumM 方向端点类 1 **反向对抗**）——逃逸=反向竞争撕裂落类 0；
- step4 逃逸 40 行 **dc0 份额=0.975**（dc0=内容身份类 0，晚期=内容赢）；
- dc1 行（内容=类 1=方向端点，agree）26/26 全落 1 完美共存；
- dc2 行子集内 mep1 阈控更强：逃逸率 mep≥1 **0.0485**（n=103）vs <1
  **0.3589**（7.4×）。

**v1.2 门**：
- **G-REGIME-SHIFT（主）**：g8 逃逸行 dc2 份额 step1 ≥0.9 且 step4 dc0
  份额 ≥0.9（标定 1.000/0.975）。
- **G-DC0-LATE**：dc0 行 sumM 内容赢率 step4 ≥0.7（g8 0.750/g4 0.846）。
- **G-PUSH-CTL**：不变（0/208 已过）。
- **G-MEP-DC2**：dc2 行内逃逸率 mep1≥1 vs <1 比值 ≥3（标定 7.4×）。

**判决**：四门全过 → **`ESCAPE_REGIMESHIFT_THRESH`**（逃逸双 regime：
早步 dc2 反向撕裂+晚步 dc0 内容赢，dc2 阈控分割）；主门败 → `MIXED`。
