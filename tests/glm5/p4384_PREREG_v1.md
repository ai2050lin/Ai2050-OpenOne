# P4384 PREREG v1 — 预测② gemma 方向-结果互信息正式量化（零 GPU）

## 动机与张力澄清
P4381 预测②原文「gemma 任何子空间限制注入的方向-结果互信息≈0」与 P4380 纯端点（纯度 1.0×5）表面矛盾。本相位把两种「方向」分开量化：
- **A（均匀剂量方向）**：P4380 g8 六臂（ax{j}{s}）× 塌缩类 am 的互信息 MI_A——量化「纯推方向可读性」。
- **B（行依赖位移方向）**：P4374 fullD/wrong/samed 臂注入 delta 位移的主导带符号端点 X=(j*,s*) 与 am 的互信息 MI_B——量化「donor delta 位移方向可读性」（P4379/P4381 预测②的真实对象）。

## 方法
- MI=plug-in离散互信息；显著性=行内置换（shuffle am，2000 次）零分布；报告 MI、置换 p、MI/H_Y 占比。
- qwen 同口径计算作对照（预期 MI_B>0 部分中介）。

## 判决门（预注册）
- MI_A>0.3 nat 且 MI_B<0.05 nat 或置换 p≥0.05 → **PRED2_SCOPED_ROWDELTA**（预测②按原文被 P4380 否定，行依赖位移方向可读性≈0 确认——条款限定）。
- 双高 → PRED2_REFUTED；双≈0 → PRED2_CONFIRMED。

## 陷阱（selftest）
1. MI 手算：独立=0、完全依赖=H_Y；
2. 置换 p 边界（obs≥null 全部→p=1/(n_perm+1) 下界）；
3. 端点键解析一致。
