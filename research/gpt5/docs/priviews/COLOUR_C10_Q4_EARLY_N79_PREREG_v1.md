# COLOUR_C10_Q4_EARLY_N79_PREREG_v1

## 0 定位
功效升级复跑轮（power-upgrade rerun）。Phase 3791（C9，run-f_1es0wt）判决 **EARLY-PARTIAL（D16）× EWIN@L2-6**：早窗 L2–6 阻断使 flip 0.725→0.375（gain_E=0.350 < 门 max(0.15,0.5×flip)=0.3625，差 0.0125），三对照全过（shamE flip 1.0 强层对照、blockrndE 0.675、base keep_prior 0.975）。C9 功效实测：Δ=10pt、n=40 achieved power 0.516、**n_required=79**。本轮以 80 物（n=80≥79）复跑同一预注册设计，解决 EARLY-CAUSAL vs EARLY-PARTIAL。

## 1 不调阈值声明（纪律）
判决门与 C9 预注册**同形同值，判决后不调阈值**：主判门 gain_E≥max(0.15, 0.5×flip(near-k4))；PARTIAL 档 0.15≤gain_E<门；NULL 档 gain_E<0.15；对照失效→CONFOUNDED（flip(shamE)<flip(near-k4)−0.15 或 flip(blockrndE)<flip(near-k4)−0.10）。修订仅本文件追加 §10。

## 2 设计（与 C9 逐项同构，仅 n 扩容）
- 5 臂 × **80 物** × 2 帧 = 800 行：base；near-k4（4 句错误教学）；near-k4-blockE（阻断教学 span keys@L2–6）；near-k4-shamE（同键阻断@L12–16，层对照，真实阻断路径）；near-k4-blockrndE（等宽确定性伪随机 span@L2–6，span 对照）。
- 物料：rank 1–80 按归档先验边际排序（archived_priors 同函数）；**前 40 物与 C7/C8/C9 逐字同源**（base 臂前 40 题 input_ids 与 C7 归档逐位一致断言，R-MET-55/57 锚子集）；rank 41–80 同模板新增（边际 ≥3.72，无归档锚如实声明）。
- 窗位数据驱动常量（R-MET-56 精神）：主窗 E=[2..6]（C8 归档 dom 早层峰区）、sham 窗=[12..16]（中层塌陷区），冻结于协议。
- 模型：Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4，R-MET-52 已过）；freeze 继承 acquisition 显式覆盖快照字段（R-MET-57）。
- 技术门：roundtrip 800/800、repeat 逐位、teach 接线 >0、blockE/shamE 层特异（窗前 0/窗内 >0）；基线硬门 base keep_prior≥0.60（R-MET-55）。
- 终点：行为（答位十一色 argmax flip/keep_prior）；投影（物名首 token 36 层 dom 全曲线，副终点 D25 剖面）。

## 3 功效
n=80（n_required=79 达标）；对象级配对效应 d≈0.5（flip 差 0.2+）；800 行按 C9 实测 400 行 72.9s 折算 ~150s，CAP=1200s。smoke=rehearsal=全部 5 臂。

## 4 判决树
1. 技术门未过 → TECH-FAIL。
2. 基线硬门败 → NULL-BASELINE-ABSENT（E 集 NULL）。
3. 对照失效 → CONFOUNDED（E 集记 NULL，禁同子空间再开）。
4. **EARLY-CAUSAL**（gain_E≥门且对照全过）→ E 集 +1 正账：4B 竞争因果定位到早层（写入/早读端主导；与 C8 合并：4B=早层因果+晚层部分读取）。
5. **EARLY-PARTIAL**（连续第二轮）→ D16 报告，不占 E 名额；早层假设降级为弱线索（重复未过门削弱早层单独充分性）。
6. **EARLY-NULL**（gain_E<0.15）→ 与 C9 PARTIAL 合并解读：C9 趋势判为噪声，早层假设排除（合并记 NULL），C8 CONFOUND-WRITE 维持。

## 5 范围（D10/D22）
只检验颜色域、Qwen3-4B 单模型、早层窗 L2–6；EARLY-CAUSAL 不推广跨模型。副终点 dom 曲线为剖面证据不作主判。家族预算（D12）：竞争子空间 C7 正账后 C8/C9 未消耗，本轮为功效复跑同判据，不新开子空间。

## 6 去重声明
中心 method 键 `unaided-colour-c10-q4-early-n79.v1` 与关键词（双通路/竞争/教学/KV 阻断）查重，无同口径非失败运行后发射。
