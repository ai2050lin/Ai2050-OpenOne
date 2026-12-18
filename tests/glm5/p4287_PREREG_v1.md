# P4287 PREREG v1 — SINGDIR_IDENTITY_CROSS_TEMPLATE 第2奇异方向身份 + ACT跨句式排平凡可分性

冻结时间：2026-12-16 05:05（main 执行前冻结；冻结后禁止改动判据）。

## 背景

P4286 发现 L39 激活差分矩阵 D (184对×13696神经元) 奇异谱有结构（PR=0.303，
k=64 谱重构 70.7%），且第 2 奇异方向 Vt[1] 与写入向量 w39 对齐 0.254；
同时 ACT 门控 94.5% FDR 显著（T0=`{e}是一种{c}。` 单一句式），存在
「类词 token 身份平凡可分性」未排除风险（P4140 词面教训）。

## 材料与臂

- T0 = `{e}是一种{c}。`（P4273 同源 208 对，token_filter 后 184 对；
  激活复用 P4286 bilinear.npz act_l39_full (368×13696)，顺序=token_filter
  后 pairs 顺序，main 中断言 368==2×n_kept）。
- T1 = `{e}属于{c}这一类。`（类词短语词面变化，类词后置）
- T2 = `{c}当中包括{e}。`（类词前置；读出位置在类词之后，因果可见性合法）
- 三模板同 (e,c,g,kind) 网格；每模板独立 token_filter（对内 token 数相等）。

## 臂定义

- **A1（零 GPU）第 2 奇异方向身份**：D_T0 = act[0::2]−act[1::2] (184×13696)
  SVD（Vt 神经元空间，U 对空间）。对 k=0..3：
  - r_k = Wd39 @ Vt[k]（残差流写入方向，4096 维）；
  - cos(r_k, μ_c) 逐类 + max_c；
  - null：随机 64 神经元列复合方向 Wd@cols/||·|| 2000 次取 q999（预注册
    null 口径：随机等支撑集复合，非随机单位向量——后者忽略 Wd 读出几何）；
  - cos(Vt[k], w39 写入向量)；
  - Vt[k] 与 cos_l39 列 profile 的逐类相关（读出身份）；
  - U[:,k] 判别力：kind（near/far）point-biserial、13 类 ANOVA F。
  - Wd39/类词 unembedding 行：GPU 会话拉取一次落盘（Wd 4096×13696 f32、
    13 类名首 token 的 lm_head 行），分析零 GPU。
- **A2（GPU）跨句式 ACT**：T1/T2 各采 L39 末列 MLP 激活（chunk 累积，
  P4285 修正后口径）；对 top-256（w39 order，P4285 同口径 top_idx）跑
  act_gating（sign-flip 2000 次 + BH FDR≤0.05，复用 P4285 函数）。
- **A3 跨模板模式一致性**：共同对集上 D_T1/D_T2 与 D_T0 的全神经元
  pearson 相关 + top-256 内相关。

## 门（预注册判据）

- **G-SINGDIR**（对 Vt[1]）：max_c |cos(r_1,μ_c)| > null_q999 →
  SINGDIR_ALIGNED；否则 SINGDIR_UNALIGNED（k=0..3 全部报告）。
- **G-CROSS**（每模板）：frac_fdr ≥ 0.8 → SURFACE_ROBUST；
  frac_fdr < 0.5 → SURFACE_CONFOUND；其间 SURFACE_PARTIAL。
- **G-CORR**：|ρ|(D_T0,D_T1) 与 |ρ|(D_T0,D_T2) 全神经元 ≥ 0.5 →
  PATTERN_REUSE；均 < 0.2 → PATTERN_SWITCH；其间 PATTERN_MIXED。

## 判决模板

`SINGDIR_{ALIGNED|UNALIGNED}_SURFACE_{ROBUST|PARTIAL|CONFOUND}_PATTERN_{REUSE|MIXED|SWITCH}`

- SURFACE_CONFOUND 成立时：P4286 ACT 94.5% 记录降级为「词面可分性伪迹
  候选」，P4285 A4 同步降级；写入算子结论中「激活门控」一词改为
  「句式内统计判别（词面混杂未排除）」。
- SURFACE_ROBUST + PATTERN_REUSE：类知识门控跨句式复用，平凡可分性排除。

## 风险登记

- T2 类词前置改变句法角色（主语 vs 宾语补足），若 T2 单独崩塌而 T1 稳，
  判 SURFACE_PARTIAL 并记「位置敏感」注记，不作 CONFOUND 判决。
- 类名首 token unembedding 行可能与整词多 token 不一致，只作旁证不入门。
- 每模板 token_filter 后对数不同（预计 T1/T2 各 ~180-200 对），ACT 门
  frac 分母=该模板实测量；跨模板相关只用共同对。
- selftest 陷阱：SVD 符号不定（|cos|）；chunk 累积（P4285 教训）；f/g
  顺序打乱检查；pearson 常数列除零。
