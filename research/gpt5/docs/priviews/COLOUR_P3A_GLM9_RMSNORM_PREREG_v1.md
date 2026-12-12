# P3a 预注册：GLM-9B final RMSNorm 成分分解 + γ 干预（E3 跨模型复验）

**Phase**：3837 ｜ **日期**：2026-12-08 ｜ **target**：glm5 ｜ **轨道**：GPU（RTX 5080 16G，层流引擎 kv_bf_glm9）
**家族**：跨模型复验家族 1/3 ｜ **E 级目标**：E3（=E1 剖面 + E2 干预 + 跨模型对照 P2i/P2m）

## 1. 问题

三层分解（v2 终稿）的机制闭合链 P2i–P2m 全部在 pythia-160m（GPTNeoX，LayerNorm 带 γ+β）上证得。GLM-4-9B 是不同架构（RMSNorm，无 β；40 层；hidden 4096）。跨模型问题：
1. **成分级**：发射位 taught−conflict margin 的跨案例方差，是否同样由 γ gain 载体主载（rms 幅值项次要）？
2. **维级**：γ⊙h⊙dW 的逐维贡献是否同样分布式（top-K 捕获有限、split 不稳定）？
3. **干预面**：final norm 参数不在 forward 路径（零近似），γ 定向增益（∂gap/∂γ 解析方向）能否可控移动 margin，还是如 P2m 被结构效应淹没？

## 2. 材料（逐位复用 C21 归档，零新材料）

- 归档：`tests/gpt5/result/unaided_colour_c21_glm9_zhconflict_v1/questions.jsonl`（896 行，含 input_ids/noun_span/teach_span 等）。
- 取 **base + conflict-ask-en** 两臂各 128 行（64 对 × 2 帧）= 256 行。taught 从 case_results.jsonl 按 case_id join。
- **锚**：重跑两臂的逐案例 winner（22 列跨池 argmax，en 单 token 列）必须与 case_results.jsonl 逐位一致 256/256；conflict-ask-en en_win 率复现 0.8438。
- 口径同 C21：COLORS 11 色、en 单 token 列（tokenizers 孤立编码 ids[-1]）、末位 logits、bf16。

## 3. 前向与拆分

- 引擎：`from kv_bf_glm9 import Engine`，`bounded_engine(Engine)()`，GpuLease + inference_mode（同 C21 acquire）。
- 手动逐层前向（embed→rope→40 层 qkv/attention/mlp，同 C21 run_group 骨架，无阻断臂）→ 抓末位 pre-final-norm 残差 h（256×4096）。
- **拆分门**：手动 RMSNorm（x̂=h/rms(h)；logits=lm_head(γ⊙x̂)）vs `model.logits(h)`（=lm_head(norm(h))）逐位 max|diff|<5e-3（bf16 容差）。
- W_U=lm_head.weight（GPU 常驻）；dW=W_U[taught_id]−W_U[conflict_id]（conflict=(taught+5)%11，C21 指派）。

## 4. E1 成分级与维级（跨案例 spearman，n=128/臂）

- 主 gap = logit[taught]−logit[conflict]（margin 口径；副报 taught−max(其它 9 色)）。
- 分解恒等式：gap == M/rms，其中 M=(γ⊙h)@dW、rms=||h||/√d。**恒等式门：逐位 rel<1e-4**。
- 反事实归因（乘积结构，P2i/P2l 同构）：ρ_rmsfix=corr(gap, M/rms̄)（幅值冻结）、ρ_Mfix=corr(gap, M̄/rms)（载体冻结）。
- 维级：c_d=γ_d·h_d·dW_d/rms，逐维跨案例 |spearman| 排序；主 K=20、敏感性 K=50；联合捕获=top-K |ρ| 维的贡献绝对值之和/全体之和（≥0.70=可稀疏局域）；split-half（pair 前半 32 对 vs 后半 32 对）top20 Jaccard。
- 判据（D10）：ρ_rmsfix≥0.85 且 ρ_Mfix<0.50 → 载体主载；ρ_rmsfix<0.60 → 幅值主载；其余 MIXED（D16 预注册档）。

## 5. E2 干预臂（全部零近似重算，共享一次前向）

- self（恒等门：逐位==基线）；
- **directed**：Δγ=λ·normalize(h̄⊙dW/rms̄)·s，s=||γ||（解析梯度方向），λ∈{0.5,1,2}——终点 Δmargin（taught−conflict）与 Δacc（winner 口径）；
- shuffle：γ 维序置换 ×5 seed（结构破坏零分布，报 p95）；
- zoom：γ×{0.9,1.1}（纯幅值对照）。
- 判据（D10 分布形状+零分布倍数）：directed Δacc > shuffle p95 → 定向可控；否则 UNCONTROLLED（P2m 同构对照）。

## 6. 判决树

- **GAIN-CARRIES-CONTROLLED**（E3）：载体主载 + directed Δacc>shuffle p95。
- **GAIN-CARRIES-UNCONTROLLED**（E3）：载体主载 + directed 不超 p95（与 P2m「定向不可控」跨架构复现）。
- **RMS-CARRIES / MIXED**（E1/D16）：幅值主载 / 其余。
- TECH-FAIL：任一门未过。
- **E3 认定**：E1（剖面）+E2（干预）+跨模型对照（与 P2i gain 主载/P2m 定向不可控并列报告异同）三要件齐备方记 E3；用词按 D10（剖面/线索），报 MDE。

## 7. selftest 合成清单

1. RMSNorm 手写 vs model.norm 数值恒等（GPU 小张量）；
2. 分解恒等式 gap==M/rms 逐位；
3. 反事实归因合成：已知 M/rms 双信号 → 三分支正确触发；
4. directed 方向性合成：线性系统加 Δγ 后 margin 按 λ 单调上升；
5. shuffle 臂 seed 固定可复现；6. 锚 join 断言（case_id 全匹配 256/256）。

## 8. 成本与风险

- GPU：一次前向 256 行（2 臂 × 2 帧，批 12→22 packet，40 层）≈ C21 单臂成本；全部干预共享该前向（GPU 上重算 logits，lm_head 常驻）。
- 风险：bf16 h 抓取精度（fp32 收尾）；winner 口径必须与 C21 完全一致（en 池孤立编码）；若 rms 主载则 P2i 的 LayerNorm gain 主载不跨架构——如实并列（这正是对照点）。
