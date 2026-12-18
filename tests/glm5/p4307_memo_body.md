### P4307 — 类词槽主效应方向 vs unembedding 类词行：三模型全 DIVERGED [零 GPU]

**装置**（PREREG v1 冻结 sha=f664242a…；纯 CPU，零 GPU）：三模型冻结
vectors.npz（P4284/P4305/P4306 mains_k）per-layer cos vs unembedding 类词
token 行均值参考（首 token 行敏感性对照）；门 G-CLASSDIR=late 中位 0.3
+ rand 行臂（seed 4307，100 行）q95 显著性参照。

**判决 KDIR_0OF3_ALIGNED**（两次运行 bit 级一致；selftest 4/4）：

| 模型 | 水果/动物/家电 late cos | rand q95 | 判 |
|---|---|---|---|
| glm 9b | −0.001 / +0.027 / +0.031 | 0.132 | DIVERGED（全 < rand） |
| qwen 14b | +0.048 / +0.031 / +0.064 | 0.011 | DIVERGED（弱超 rand） |
| gemma 4b | +0.213 / +0.153 / +0.140 | 0.018 | DIVERGED（10× rand 但 <0.3） |

**理论意义**：
1. **类词槽主效应（三模型最大槽，方差占比 .49/.54/.23）方向与类词
   unembedding 行近正交**——排除「k 槽主效应=直接给类词 logit 加分」
   的最简解释。类词写入不经类词行读出。
2. 与 G-AXIS 双 DIVERGENCE（P4284/P4305）合并：**类词槽写入方向既不落
   P4246 谱系抽轴也不落类词读出行**——写入端坐标系与读出端坐标系系统
   性分离，读出映射非恒等。这与 P4297/P4302「翻号在读出级」、P4147
   「信号头=读出指示器非写入者」汇成一致图景：**AX6 读出竞争的写入端
   与判决端之间存在非平凡换算层**（账本格式 AX3 的实例化方向）。
3. gemma 4b 有弱结构信号（cos .14-.21，10× rand q95）而 glm/qwen 近零
   ——小模型读出端更「直通」、大模型换算层更深的候选假说（单点观察，
   不升结论）。

**局限与硬伤**（严格审视）：
- 0.3 门任意（无先验）；gemma .21 距门不远——「弱对齐」解读保留。
- 参考行=单 token 行（三词在 glm/qwen 均 1 token、家电 gemma 2 token），
  未控「句尾下一 token 预测（句号/终止）」混杂——cos 低可能因为主效应
  部分用于终止符准备，而终止符行未对照；rand 行臂不控制该混杂。
- 主效应方向为 ANOVA 口径（相对总均值），非配对差口径（P4284 已登记
  两者 descriptive 一致）。
- 全层曲线（report cos_mean 40/40 层）未在正文呈现，晚带结论以
  late 带中位数为准。

**下一步**：终止符/下一 token 行对照臂（零 GPU 补充分析，检验混杂③）；
理论 v3.33（并入 P4305-P4307：AX2 [C,C,P]+账本形态规模梯度+写入端/读出
端坐标系分离）；M2 最小性主检验（SAE 基线后）；gemma 谱系采集进 proposed。

**脚本/产物**：tests/glm5/p4307_kdir_unemb.py；
tests/glm5/result/p4307_kdir_unemb/{report_main.json, main_console.log}。
