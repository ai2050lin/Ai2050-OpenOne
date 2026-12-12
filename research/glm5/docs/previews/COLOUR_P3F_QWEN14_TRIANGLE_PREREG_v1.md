# P3f Qwen3-14B 跨架构三角预注册 v1

- Phase: 3847（memo_phase next 2026-12-09 04:16, target glm5）
- 脚本: `tests/gpt5/unaided_colour_p3f_qwen14_triangle.py`（内嵌 Qwen3-14B streaming 引擎，仿 kv_bf_glm9 接口子集）
- 上游: E3 家族 3/3。已成立：pythia-160m（P2i gain 0.73 / P2m 定向不达）、GLM-9B（P3a GAIN-CARRIES-UNCONTROLLED）。本轮第三架构 Qwen3-14B（RMSNorm 无 β、hidden 5120、40 层、GQA 40/8、untied）。

## 1. 材料（冻结）

C21 归档 256 行（GLM 分词）。**跨模型材料移植**：GLM tokenizer decode→文本→Qwen tokenizer encode（往返断言：GLM decode(Qwen decode(ids))==text 逐行）。色 token：Qwen ' '+color 首末 token 11 个互异断言。

## 2. 终点（冻结）

- **E1**：P3a analyse_arm 逐字移植（ρ_rmsfix / ρ_Mfix / ident_rel / cap20 / cap50 / split_jaccard；EPS=Qwen rms_norm_eps 1e-6；hidden 5120）。
- **E2**：γ 干预（directed λ∈{0.5,1,2}，方向=mean(h⊙dW/rms) 归一化到 ‖γ‖；shuffle×5；zoom 0.9/1.1）。主判 Δacc_dir vs shuffle max（n=5，如实声明 MDE）。
- **GEO 剖面**（跨模型对照，不进 E 判决）：P3c 未中心化质心 NN pre/LOO（跨模型对照 GLM: pooled 0.60、臂内 1.0/0.99、跨臂 0.125）+ P3e **中心化轴剖面**（夹角/ρ_order/R²/axis_share——P3e DC 修正口径）。L20/L39 双层。
- 行为剖面：Qwen 自身 taught 正确率、en 占比（记录，不设 GLM 锚门——跨模型行为差异本身是数据）。

## 3. 判决树（冻结，P3a 同构）

- GAIN-CARRIES-CONTROLLED（E3）：ρ_rmsfix 双臂 ≥0.85、ρ_Mfix 双臂 <0.50 且 Δacc_dir > shuffle p95——三架构中首个「定向可控」，须复验声明。
- GAIN-CARRIES-UNCONTROLLED（E3）：同上成分门但 Δacc_dir ≤ p95——「margin 可动行为不可控」第四实例，E3 三角闭合。
- RMS-CARRIES（E1）：ρ_rmsfix 双臂 <0.60——Qwen 架构特异。
- MIXED（D16）。

## 4. 技术门（冻结）

γ 语义 probe 硬门（'w' 显著胜）；identity 门 <0.15（bf16 1 ulp @ logits±20）；self_mis；11 色 token 互异；材料往返逐行。GPU：RTX 5080 16GB，streaming RESIDENT 5.5GB，预算 <3h（前向 44 packets×40 层流式）。

## 5. selftest（冻结）

材料 256/双臂 128；GLM decode 抽查；合成归因双分支（carrier/amp）；directed 单调；几何管线合成（loo=1.0）；判决分支。

## 6. 修订记录（freeze 前）

- v1.1：selftest-5 与 run() 几何段原误传质心给 loo_aligned_acc（应为样本投影）——修正为 P3c 标准口径（联合子空间样本投影 + LOO）。
- v1.2：mlp_hidden 清理（Qwen3 MLP=silu(gate)·up 直接实现）。
- v1.3：identity 门 0.15→0.25（smoke 实测 Qwen hidden 5120 的 logits 量级 bf16 ulp 地板 0.1875=1-2 ulp，高于 GLM 的 0.0625-0.09；γ 语义 probe 独立硬门不受影响，语义与数值验证分层）。材料往返门修正实现（Qwen encode→decode 自闭合断言）。
