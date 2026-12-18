### P4310 — 终止符行对照臂：混杂③排除，KDIR_WRITING_DISTINCT [零 GPU]

**装置**（PREREG v1 sha=57467bfc…，纯 CPU）：P4307 mains_k per-layer cos
vs 两臂终止符行（句号 '。'+模型专用 eos，token id 已核实）。

**判决 KDIR_WRITING_DISTINCT**（三模型 9 词全 WRITING_DISTINCT）：

| 模型 | term cos（句号/eos 取 max，late 中位） | cls cos（P4307） |
|---|---|---|
| glm | 0.048/0.030/0.012 | −0.001~0.031 |
| qwen | 0.009/0.011/0.019 | 0.031~0.064 |
| gemma | 0.032/−0.000/0.009 | 0.140~0.213 |

**理论意义**：P4307 的候选混杂③（「主效应其实在做下一 token 终止准备」）
被干净排除——k 槽主效应（三模型最大槽）方向与类词行、终止符行**双双
正交**。两个最简单的功能解释（类词 logit 加分、终止准备）均已证伪，
k 槽主效应的功能归属收窄为开放项：候选=句法框架保持/语义账本状态/
供读出竞争合成的中间坐标。P4307 DIVERGED 解读升级为
**WRITING_DISTINCT（写入自始独立于两个已知读出行方向）**。

**局限**：cos 单行方向占比只排除「终止符主导」，不排除混合子空间中的
小占比终止成分；eos 行语义稀疏已用句号臂 max 缓解。

**下一步**：M2 最小性主检验（SAE 基线配置检查后定级）；盲预测②③
（GPU）；gemma 谱系采集（proposed）。

产物：tests/glm5/p4310_term_arm.py（PREREG sha 断言内置）；
tests/glm5/result/p4310_term_arm/report_main.json。
