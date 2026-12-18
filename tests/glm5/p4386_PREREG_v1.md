# P4386 PREREG v1 — QWEN OFFAXIS CHANNEL LOCATE（预测①）

**v1.1 修订（2026-12-16 23:27）**：锚 A2 容差 5e-5 → 1e-4。理由：冻结 ref
（P4374 report wrong_donor_kd）为 4 位十进制舍入值，精确重算值与舍入 ref
的最大固有偏差为 5e-5，5e-5 容差处舍入粒度边界。A2 为复现锚非门，判决
稳健性不受影响。门常量（G_RHO/G_P/G_AX2/G_AX2_N）零改动。
v1.1 sha256 于 report 落盘时记录。

冻结时间：2026-12-16 23:16。来源登记：THEORY_COMPOSITION_v3.55「可检验预测」第 1 条
（qwen off-axis 通道定位：wrong 臂在轴 2（弱吸引子）上的改写落点与 donor 类的
Token/语义距离关系，原估 GPU 小）。装置核验后确认：本线注入为读出态级线性式
（Hp=Hr+λ·D[wrong]），落点坐标与 margin 全部离线可算；GPU 仅用于 lm_head
W_eff 行提取（qwen 引擎，<1 min）。预算降级为 GPU 极小，登记不改题。

## 1. 问题与假设

P4382（预测③ FAIL）+ P4384（预测② REFUTED 带效应量）定案：qwen 内容身份改写
（wrong 臂 donor_kd 0.869）既不经由确定性轴通道，也不经由内容携带位移方向。
本相定位 off-axis 通道的形态：

- H-graded：通道携带 donor↔recipient 相似度分级信息——语义/Token 距离越近
  改写越强（margin 单调）；
- H-all-or-none：通道不携带分级信息，落点由内容身份一步决定（距离无关）。

两假说皆合法，判决按门机械映射。

## 2. 装置与材料（逐字）

- 模型 qwen（Qwen3-14B，引擎 kv_bf_qwen14，logits=lm_head(norm(h))）。
- 材料：P4374 冻结 156 行（6 有向类对 × 26 新实体，P4338 seed_rows 顺序）×
  4 步（si=1..4）。wrong 配对取 P4374 raw（donor_pairs：kd[wrong[i]]≠kd[i]
  全行成立，selftest 断言）。
- 注入：Hp[i] = Hr_s[i] + λ_s[i]·D_s[wrong[i]]；D_s = Hd_s − Hr_s
  （P4338 states_qwen_step{si}.npz，f64）；λ_s = d0/ds 逐行（P4374 冻结
  口径逐字：d0=‖D_0@U_src.T‖（step0），ds=‖D_s@U_src.T‖，ds≤1e-8 → λ=1）。
- U_src = P19.source_subspaces('qwen', 39)（PCA3_SRC 冻结零重采）。
- valid[i] = argmax(base_s[i]) == ks[i]，base 取 P4342 base_qwen_step{si}.npz
  （与 P4374/P4382 同款）。
- am/logits 直接取 P4374 raw（wrong_c1_am / wrong_c1_logits，f32），不重跑
  前向；A2 锚保证口径一致。

## 3. 五元组（REPORT_STANDARD_v1 §1）

1. **分母**：逐步 valid 掩码行；池化 = 4 步 valid 行直接池化（不做步内
   平均再池化）。
2. **聚合层级**：行级连续 outcome（margin_donor）与行级二值 outcome
   （donor_hit）→ 池化 Spearman / 池化比率 → 门。
3. **配对方式**：无配对差；统计量 = 行级 Spearman（scipy rankdata tie
   平均，P4375 教训）；门常量 0.15 为新门（登记理由：效应量下界参考
   P4375 几何特征排除带 |ρ|<0.35 的噪声语境与本相置换 null；|ρ|<0.17
   时强制补 bootstrap CI）。
4. **基线口径**：margin_donor[i] = lg[i, dc[i]] − max(lg[i, 其余两类])，
   dc[i]=kd[wrong[i]]；lg = P4374 raw wrong_c1_logits（同臂同剂量冻结值，
   无跨臂比较故无基线错配风险）；fullD/samed 臂同公式读数仅登记非门。
5. **命名-语义**：donor_hit ≡ (am==kd[wrong]) & valid（P4374 冻结定义）；
   margin_donor ≡ 上式；Δc_k ≡ λ·(D[wrong]@U_src[k])；禁止别名。

## 4. 预测子（行级）

- **sem[i,s]** = 1 − cos(Hr_s[wrong[i]], Hr_s[i])（donor 句基态 vs 接收句
  基态，f64；零范数守门：任一方范数 <1e-8 → 该行 sem=NaN 并从 G-SEM 剔除，
  剔除数登记）。
- **tok_ent[i]** = 1 − cos(W_eff[t1(e')], W_eff[t1(e)])；e'/e = donor/recipient
  实体（ents[i%26] 顺序复现 seed_rows）；t1(·)=tokenizer(add_special_tokens=
  False) 首 token；W_eff = g ⊙ W 行（g=decoder.norm.weight，W=lm_head.weight，
  f32 CPU 提取；与读出口径 U=g⊙W[cand] 同源）。
- **tok_cls[i]** = 1 − cos(W_eff[cls(kd[wrong[i]])], W_eff[cls(ks[i])])
  （类词 token 用 P14.CLS_TOKEN1；仅 4 个不同值，次级分层非门）。
- **范数控制（强制）**：inj_norm[i,s] = λ_s[i]·‖D_s[wrong[i]]‖；主门 ρ 须在
  inj_norm 四分位内方向一致（≥3/4 分位同号且每分位 n≥30）方算过。

## 5. 门与判决树（机械）

- **G-SEM**：池化 |ρ(sem, margin_donor)| ≥ 0.15 且置换 p<0.05（2000 次
  行置换，seed 4386，双侧 |ρ|）且范数分层一致 → SEM_GRADED。
- **G-TOK**：同口径 tok_ent → TOK_GRADED。
- **G-AX2**：主导轴[i,s] = argmax_k |Δc_k[i,s]|（λ>0 与 argmax|D[wrong]@
  U_src.T| 逐行同——selftest 断言 + A3 锚）；轴 2 主导行池化 donor_hit
  ≥ 0.60 且 n≥50 → AX2_CONTENT_HOLD。
- **判决树**：graded = G-SEM 或 G-TOK → `OFFAXIS_GRADED`；否则 G-AX2 →
  `OFFAXIS_ALLORNONE_AX2HOLD`；否则 `OFFAXIS_UNRESOLVED`。
- 次级（登记非门）：轴 2 主导行内 ρ(sem, margin_donor)；ρ(sem, |Δc2|)；
  tok_cls 分层 donor_hit 表；距离 top/bottom 四分位 donor_hit 差（效应量）。

## 6. 锚

- **A1 跨相位**：P4382 wrong det/nondet 分组逐行重构（同 d=D[src]@U_src.T
  口径 + P4380 purity ≥0.9）→ 池化 n_det=311 / n_nondet=263 精确一致
  （容差 0）。
- **A2**：由 z74 am 重算 donor_hit 池化 = P4374 report wrong_donor_kd
  （容差 5e-5）。
- **A3**：λ_s>0 全行且 Δc 主导轴逐行 = argmax|D[wrong]@U_src.T| 主导轴
  （一致率 1.0）。

## 7. 结构口径最低配置

raw npz（先落盘，后 verdict）：逐行 margin_donor/donor_hit/Δc 三轴/
sem/tok_ent/tok_cls/inj_norm/主导轴/valid；逐步全表（4 步 × {donor_hit,
margin 均值, n}）；主导轴 × (ks,dc) 有向类对边际直方图；置换 null 分布
摘要；bootstrap CI（2000 次）。

## 8. 探索性登记（非门，不进判决）

- gemma 同指标描述性输出（P4374 gemma donor_kd 0.551 未达门，不引用内容
  身份结论）；gemma tok_ent 记 NOT_ESTIMABLE（tied-embedding 引擎读出
  口径不同，不跨引擎提取）。
- sem 与 tok_ent 的原始相关（混杂披露）。
