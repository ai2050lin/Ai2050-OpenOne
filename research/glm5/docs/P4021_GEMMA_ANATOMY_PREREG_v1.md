# P4021 PREREG v1 — gemma 深层衰减 3.5× 层位解剖

登记时间：2026-12-12 09:31。Phase 号：4021（memo_phase.py 取号）。
性质：层位解剖（机制定位），gemma-3-4b-it 单模型 + GLM/Qwen report 对照。
P4018 发现：μ_c1u 从 L0 0.982 衰减到 L29 0.615（GLM/Qwen 仅 −0.10），
衰减率 3.5×。本轮定位衰减的层位结构。

## 1. 科学问题

1. gemma 衰减从哪一层开始、是否渐进？
2. 衰减是否与层型（full_attention 5/11/17/23/29 vs sliding）关联？
3. 三模型衰减形态（归一化深度）差异的形状。

## 2. 数据

- 重采：p4018 材料（276 句，fb988ea0d53f830f）在 gemma-3-4b-it 上
  全层捕获（34×276×2560 fp32 ≈ 96 MB 落盘），parity 绊线继承。
- 一致性校验：重算 L29 的 C1u μ_cos 与 4018 report_main.json 之差
  < 1e-3（同引擎同口径；bf16 跨进程允许微小非确定）。
- GLM/Qwen 对照：只读其 report_main.json 的 layer_profile_C1u
  （4012/4017），不重采。

## 3. 分析定义

- profile：per-layer C1u μ_cos（lock isa 臂，P4018 口径）。
- 衰减起点 d_75 = 首个 profile < 0.75 的归一化深度 l/(N−1)。
- 衰减增量 δ[l] = profile[l−1] − profile[l]；层型分组
  （full vs sliding）比较均值。
- per-layer 锥角/域 gap（gemma descriptive）。
- 三模型形态：归一化深度坐标下 profile 曲线并排。

## 4. 预注册门

- **G-D1**（衰减起点早）：d_75(gemma) < min(d_75(GLM), d_75(qwen))。
- **G-D2**（层型关联）：sliding 层平均 δ > full 层平均 δ，组标签
  置换 p < 0.05。若方向反转或无差异 → 登记衰减非层型特异。
- descriptive：锥/域 gap 逐层演化、三模型并排形态。

## 5. 绊线与边界

- parity 绊线继承（逐块 vs 官方，rel<2e-2）。
- profile L29 一致性校验 < 1e-3。
- GLM/Qwen 对照仅用已落盘 report（口径 4012/4017 冻结），层位
  结构解剖只在 gemma 上做；跨模型形态对比为 descriptive。
- 结论不外推机制因果（层型关联≠因果）。

## 6. 资源预算

gemma 独占 GPU；重采 276 句 ≈ 6–8 min；分析 < 5 min。总 < 3 h。
