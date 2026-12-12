# P6Q_ISO_FULL_PROFILE_PREREG_v1

Phase 3927 — P6q 孤立前向全层剖面 vs FULL 对照：上下文压制量的层分布（词表×上下文交互定位到层窗）。

## 背景
- P6p（3924）SELF-DRIVEN：实体类几何早窗增益=词内计算（g_self：A +0.0687 / B +0.0279）；问题框架 +0.0001、fewshot 微压。
- 悖论线索：B 词表所有静态点（bare/ISO0 L0-6）类几何更高，但 FULL-L38 反转（A 0.511≫B 0.456）。假说：上下文对类几何的压制量词表依赖。
- 未决：压制发生在哪层窗？是均匀背景还是集中于特定窗（如晚窗检索域重建期）？

## 设计（无干预，纯捕获对照）
- ISO0：prompt=实体词本身（词内计算终点），64 行/词表，capture_fixed 全层 L2..38 步 2（19 层，与冻结 FULL r_scan 网格完全一致），entity spans=全 token，l1 标签 16 类。
- FULL：复用冻结报告 r_scan（A=p6c 3907，B=p6h 3914，同一网格、同一 r_between 口径、同一标签集）。
- A 词表=p6c GROUPS，B 词表=p6h GROUPS。

## 度量与判决门（先固定后跑）
- supp(v, l) = r_iso0(v, l) − r_full(v, l)（正=上下文压低类几何）。
- Δsupp(l) = supp(B, l) − supp(A, l)。
- early 窗=L2-16（8 层均值），late 窗=L28-38（6 层均值）。
- **主判据 LATE-DOMINANT**：Δsupp_late − Δsupp_early ≥ 0.02 → B 的上下文压制集中于晚窗（词表×上下文交互定位到 L28-38，与检索域重建窗重合）。
- **UNIFORM**：|Δsupp_late − Δsupp_early| < 0.02 → 压制层分布无词表分化（悖论须另找机制）。
- **EARLY-DOMINANT**：差 ≤ −0.02 → 压制集中在早窗（与 P6p 早窗增益差同源）。
- 次级（描述性）：①ISO0 自身轨迹是否有晚窗爬升（r_iso0 late − early）；②supp 峰值层位两词表对照。

## 判决意义
- LATE-DOMINANT → 晚窗词表差异=上下文在检索域重建期对类几何的处理差异（A 族重建增益、B 族受压），接 P6l/P6m VOCAB 链条闭环到层窗与机制候选。
- UNIFORM → FULL 晚窗差异须来自词内计算轨迹本身的晚窗分化（ISO0 晚窗剖面直接检验），假说转向。

## 纪律
- 无干预无 patch；capture 用 p6h.capture_fixed（全局宽度）；ISO0 64 行过 capture 自检门（std>0+范数>5）；冻结 FULL 数字只读不改；判决门固定于本文件，跑前不改。
