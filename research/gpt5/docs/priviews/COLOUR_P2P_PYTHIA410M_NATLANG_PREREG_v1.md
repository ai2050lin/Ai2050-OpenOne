# P2p 预注册：pythia-410m 自然语言规模检验（domain-gen family 3/3）

Phase 3835。背景：P2n（3833）DOMAIN-DECORRELATED（E1，160m ρ(gap,chain1 acc)=−0.59）；P2o（3834）
AMPLIFY-DEAD（D16，R=8 反降确立度 4/16，调制检验 160m 无基座）。第 3 轮合并检验规模变量：
410m 上 (a) NL 任务确立度是否抬升（调制检验是否有基座）；(b) 强耦合 |ρ|≥0.85 是否随规模出现；
(c) R=8 增强教学在 410m 是否仍反降（AMPLIFY-DEAD 是否 160m 特异）。

## 资产
- 本机新下载 EleutherAI/pythia-410m checkpoint 子集 17 个：main、step0、step9000×(1..14)、
  step143000（≈29GB，fp32 safetensors）。子集均匀覆盖训练轨迹；ρ 估计点数 17（预注册明确：
  子集采样可能混叠 155 点振荡，160m 对照用同子集从 P2n 归档重算（零前向），非 155 点全量）。
- 材料逐字同 P2n/P2o（同 seed、同 16 对物体、同 12 物质池、同 taught 指派；token id 用 410m
  tokenizer 现算，单 token 断言重跑）。

## 设计
- 两臂 R∈{1,8}（P2o 口径逐字：teach 重复 r 次 + fill + rel/dir），17 ckpt × 64 forward+贪心。
- gap 口径逐字同 P2n（'\n' − max_m lg[' '+mat] 于末位；final-ln lens 恒等式门）。
- 160m 同子集基线：P2n/P2o 归档 aggs 过滤到 17 ckpt 重算 ρ_R1/ρ_R8 与 max acc（描述性对照，
  非门）。

## 技术门（fail-fast）
1. 材料池断言（410m tokenizer）；roundtrip 96/96；argmax 决定性每 ckpt 每臂 case0 两次前向；
   ln 恒等式 <0.05（hook 快照在贪心前——P2n/P2o 教训）；臂标签显式入行——P2o 教训；
   verdict 参数口径（分数）与 selftest 断言一致。

## 判决树（主臂 R=1@410m，按序）
0. TECH-FAIL。
1. MATERIAL-DEAD（D16）：max chain1 acc(410m) < 4/16。
2. SCALE-COUPLING-STRONG（E1）：|ρ(gap,chain1 acc)| ≥ 0.85 且 max chain1 acc ≥ 6/16——
   强耦合随规模出现，P2n 外推失败被规模限定。
3. SCALE-INVARIANT-WEAK（E1）：max chain1 acc ≥ 10/16 且 −0.60 < ρ < 0.60——确立度抬升而
   耦合仍弱，调制假说在规模维度也失败。
4. MIXED（D16）：其余（含部分确立度/中间 ρ）。
副报（剖面级）：R=8@410m max/mean chain1 acc vs 160m 的 4/16（AMPLIFY-DEAD 规模特异性）；
ρ_R8@410m；160m 同子集基线 ρ；gap 振幅对照。

## 用词约束
- E1=剖面规律；「随规模出现」=共变陈述（两规模两臂剖面），非因果；17 点 ρ 报 MDE 敏感性
  （n=17 下 |ρ|≥0.85 门的有效性如实声明）。
- 判决消息惰性构造；logits=W@h；.venv/Scripts/python.exe -u -X utf8。

## 预算
CPU ≈ 410m×64 forward×17 ckpt ≈ 20-30 min。产物 unaided_colour_p2p_pythia410m_natlang/。
domain-gen 家族 3/3（D12 预算用满；无论判决如何，家族关闭，规模维度的后续属新子空间另取号）。
