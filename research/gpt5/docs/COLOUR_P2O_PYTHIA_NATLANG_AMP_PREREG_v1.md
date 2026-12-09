# P2o 预注册：pythia-160m 增强教学耦合恢复（domain-gen family 2/3）

Phase 3834。背景：P2n（3833）判决 DOMAIN-DECORRELATED（E1）——NL 域 ρ(gap,chain1 acc)=−0.59
（差 0.01 未达 −0.60 部分门），副报 ρ_xdomain=0.80（gap 动力学跨域泛化）、ρ(direct acc,gap)=−0.75。
待裁决问题：「先验强度是耦合强度的调制变量」假说——增强教学（teach 句重复 R=8）抬高链式任务
确立度后，强耦合（|ρ|≥0.85）是否恢复？

## 设计
- 材料逐字同 P2n（同 seed=2026120818、同 16 对物体、同 12 物质池、同 taught 指派）。
- 两臂：R=1（逐字复现 P2n prompt，作基线+归档逐位锚）与 R=8（teach 句重复 8 次：sents =
  [teach]×8 + [fill, rel]；direct 臂同规则 [teach]×8 + [fill, dir]）。其余（'\n'、Question…
  Answer: 模板、贪心 ≤4 步计分、gap 口径）逐字同 P2n。
- 每 ckpt 64 forward（R=1 与 R=8 各 direct 16 + chain1 16）。155 ckpt（main+step 系列，P2b 同源）。

## 技术门（fail-fast）
1. 材料池断言、roundtrip 96/96（两臂全部 prompt）。
2. argmax 决定性：每 ckpt 每 R 臂 case0 两次前向 top1 相等。
3. ln 恒等式 <0.05（hook 快照在贪心前，P2n 教训）。
4. **R=1 复现锚**：R=1 臂 chain1/direct acc 逐 ckpt 与 P2n 归档 report.json aggs 逐位相等
   （CPU 确定性；任何不等 → TECH-FAIL）。此为预注册的外部锚（替代新域无归档问题）。

## 判决树（按序）
0. TECH-FAIL：任一门不过，禁解读。
1. AMPLIFY-DEAD（D16，E 账本 0）：max chain1 acc(R=8) < 6/16——增强教学未抬高确立度，调制检验无基座。
2. MODULATION-CONFIRMED（E1）：ρ(gap, chain1 acc) 在 R=8 下 ≤ −0.85 且 max acc(R=8) ≥ 6/16
   ——强耦合随确立度恢复，调制假说确认。
3. MODULATION-ABSENT（E1）：max acc(R=8) ≥ 10/16 且 −0.60 < ρ_R8 < 0.60——acc 升至高位而耦合
   不恢复，强耦合为颜色域特异。
4. MIXED（D16）：其余（含 −0.85<ρ_R8≤−0.60 部分恢复）。
副报（剖面级）：R=1 vs R=8 的 acc 曲线族对照；ρ(direct acc,gap) 两臂对照；frozen6 剖面。

## 用词约束
- E1=剖面规律；「调制」限于确立度（acc 水平）与耦合强度（ρ 幅值）的共变陈述，非因果断言
  （无权重/激活干预，去重重启混淆并列）。
- ρ 差 0.01 类边界结果如实报 MDE 敏感性。
- 判决消息惰性构造；logits=W@h；.venv/Scripts/python.exe -u -X utf8。

## 预算
CPU ≈ 2×P2n ≈ 45 min。产物 report.json + scan_results.jsonl → unaided_colour_p2o_pythia_natlang_amp/。
domain-gen 家族 2/3（D12 预算内）。
