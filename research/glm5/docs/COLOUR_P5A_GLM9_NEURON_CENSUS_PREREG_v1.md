# COLOUR_P5A_GLM9_NEURON_CENSUS_PREREG_v1.1

v1.1：M2a/M2b 计算块集冻结为与 M3 相同的 8 块集 {8,16,20,24,28,32,36,39}，
门均为「任一块 adj ≥ 3」。其余同 v1。

Phase 3859 ｜ E1（剖面，观测）｜ GPU 精确捕获 + CPU 分析 ｜ 依赖：P3i（3851）npz+meta、P3j（3852）置换机器、kv_bf_glm9 引擎

## 0. 动机（Phase 3857 方向判决三联之①）

P5 转向神经元级存储-检索解剖。P3i 材料只有块边界残差流，MLP 神经元激活（SwiGLU
中间态，13696 维/块）未被存档。本轮在 GPU 上以与 P3i 逐位一致的管线重跑 264 prompts，
精确捕获每块神经元激活（块内中间残差→post_attention_layernorm→gate_up→silu·up），
做神经元×属性×ask×层选择性普查，并以 down_proj 读出方向对接色子空间——检验
「神经元集是否构成色子空间的参数级对应物」（编码双重分布式预言）。

## 1. 对象与材料（冻结）

- 材料：P3i gen_material_v2()（66 item × 4 ask = 264 行），逐行与 P3i meta.jsonl
  哈希比对一致；prompt 逐行与存档完全一致。
- 捕获：NN_L{b} = 块 b 神经元激活（264×13696 fp32，b=0..39）；H_L{b+1} 同 P3i 口径
  重存。身份门：重算 H 与 P3i 存档逐层 max|Δ| < 1e-3（预期 0，同引擎同顺序）。
  身份门失败 → 停止，报错，不进入分析。
- 因子：color(11)/size(3)/texture(2)/noun(22)/ask(4)。行序固定 = meta 顺序。

## 2. 主判 M1：神经元响应普查（eta² 热力图）

- 统计量：eta²_n,f = SS_between/SS_total（264 行按因子 f 分组）。置换零分布：
  ask 层内置换因子标签（保持 4×66 结构与类计数），n=200。
- 层剖面统计量 S_f(b) = top-64 神经元 eta² 均值；adj = (S_real − null̄)/null_sd。
- 门：color 在存储带（b∈[8,24]）至少一层 adj ≥ 3 → 骨干存在；全 40 块无一层
  过门 → NEURON-DIFFUSE。size/texture/noun 同口径并列报告（noun 预期强，不作门）。

## 3. 次判 M2：跨 ask 守恒（配对，P3j 机器）

- M2a（roster 守恒）：仅用 ask='combined' 臂选 color-eta² top-128 神经元（选择不碰
  另一臂）；两臂（color / combined）内臂内中心化→11×128 色质心矩阵；配对余弦
  ρ = cos(vec(Ca), vec(Cb))。零分布：臂内色标签置换 n=200。门：adj ≥ 3。
- M2b（roster 重叠）：每神经元 color-eta² 的两臂 Spearman 相关（全 13696）；
  零分布：神经元对应随机置换 n=200。门：adj ≥ 3（描述性并列）。

## 4. 三判 M3：神经元集→色子空间参数级对应物

- 块集：{8,16,20,24,28,32,36,39}。每块：pooled eta²_color top-K=256 神经元；
  读出方向 = W_down[:, topK]（4096×256，GPU 上自引擎权重取）；V=orth 列空间。
- 色子空间：npz H_L{b+1} 主臂（color vs combined）臂内中心化色质心矩阵 Cc
  （P3k/P3j 口径），SVD 取 r=10 右奇异向量 Q（4096×10）。
- 统计量：f = ‖Qᵀ V‖²_F / 10（每主方向 cos² 之和的平均）。零分布：每块随机
  256 神经元集合 n=200（同管线）。门：至少 2 块 adj ≥ 3。

## 5. 判决（冻结分支）

- NEURON-BACKBONE-LOCKED：M1 过门 且 M2a 过门 且 M3 ≥2 块过门
  → 神经元骨干存在、跨 ask 守恒、且构成色子空间参数级对应物。
- NEURON-BACKBONE-CONSERVED：M1+M2a 过门、M3 不过 → 骨干守恒但子空间对应弱
  （分布式成分主导，对接双重分布式预言）。
- NEURON-DIFFUSE：M1 全 40 块不过门 → 神经元级无强选择性。
- 其余组合 → MIXED（D16 如实并列）。

## 6. 工程纪律

- selftest：①eta² 恒等式（手算小例）+ planted 场景（强神经元被检出、置换门失败
  场景 flat 内）；②置换零分布同构（planted real≫null）；③W_down 读出方向投影
  恒等式（随机小权重手算一致）；④材料哈希/文本比对函数；⑤身份门阈值路径。
- 置换与选择独立性：M2a 选择仅用 combined 臂；M1 选择用全 264 行（与 M3 共用
  pooled 选择，M3 属对应性检验非守恒检验，不构成循环）。
- GPU：一次只跑一个模型；预计 < 10 分钟；身份门失败即停。冻结后改动重走四段。
