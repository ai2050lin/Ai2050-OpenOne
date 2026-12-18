# P4350 PREREG v1 — 符号-kd 行级互信息

## 查重
- Grep `tests/glm5/` + MEMO：P4346/P4347/P4348 检验的是「方向/占比→flip 行为」，无任何相位直接检验「v_ij 符号 × kd 行级互信息」。P4349 第 12 条 next 为首次。无重复。

## 冻结输入（sha256 于 report 登记）
- `result/p4338_gen_rule2/states_{model}_step{0..4}.npz`（Hr/Hd, 156×W；行序=seed_rows 与 P4338 断言一致：ks outer→kd→e）
- `P19.source_subspaces(model, last)` → U_src (3,W)（与 P4340/P4346 同源同调用）
- 主轴：qwen=0、gemma=1（P4346 gate axis_flip_c1 argmax，冻结引用）

## 假设（P4349 结论直接检验）
写通路信息载体=逐行带符号标量 v_ij=(D@U_src.T)[:,j]；若成立，v_main 的符号（或连续值）应行级编码 kd。

## 指标与门
- MI(sign(v_main), kd)（nats；置换检验 n_perm=1000，行内置换 kd）
- 连续 AUC：v_main 对 kd 的 one-vs-rest 平均 AUC（同 perm）
- 轴特异性：主轴 MI ≥ max(其他两轴) 且比值 ≥1.5
- ks 对照：MI(v_main, ks) 应 < MI(v_main, kd)（delta 写入目标类）
- 阳性内标：step0（种子态 delta，P4319 已证写入存活）同口径必须显著；不显著则仪器作废、全案停。

## 判决树
- step0 内标 PASS 且 step1-4 主轴 MI 显著+特异+kd>ks → **SCALAR_SIGN_CARRIES_KD**
- 显著但不特异（任一对照轴也显著）→ **SCALAR_SIGN_DIFFUSE**
- step0 PASS 但 step1-4 全不显著 → **SIGN_LOST_ON_GENERATION**
- step0 内标 FAIL → **INSTRUMENT_FAIL**（全案停，禁改门）

## 严格审视预登记
1. U_src 为 src 态质心轴——若生成态几何偏移，v 投影符号可能失义（与 P4344 负相关发现一致的可能来源）；SIGN_LOST 不直接否定「带符号标量」本体，只否定「在 U_src 主轴上」。
2. 步 1-4 的 delta 含生成 token 语义（吗/？等），符号-kd 关系可能被帧切换稀释——按步分层报告。
3. MI 用离散符号 bin 会丢失连续信息；AUC 连续值并行报告。
4. n=156 行、3 类：MI 偏差用 Miller-Madow 修正可选，主门以 perm p 值为准。

## 预算
零 GPU；运行 <5 min/模型。
