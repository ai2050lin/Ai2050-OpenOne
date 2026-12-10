# COLOUR_P3N_GLM9_PLANE_IDENTITY_PREREG_v1

Phase 3856 ｜ E1（剖面）｜ CPU 零 GPU ｜ 依赖：P3i（3851）npz、P3k（3853）机器

## 0. 动机

P3k 判决 PLANE-LOCKED：ask 条件变换能量集中顶平面（c1 0.205 vs null 0.090，53σ），
但顶平面不载色轴（containment 低于 null）。问题：**主平面载什么？** 本轮把 L20/L39 主
旋转平面对上两层身份探针——属性载荷与 unembedding 词元投影。

## 1. 对象定义（冻结）

- 臂对：ask='color' vs 'combined'，66 item 按 item_id 配对（P3k 口径）。
- 层：L20（npz H_L21）、L39（npz H_L40）；臂内中心化；已定子空间 Qa=orth(span(Aᵀ))
  （P3k v1.1 修订）；R=Procrustes；L=log(R)；top-1 平面（θ=|Im λ| 最大）经 Mq 映射回
  native 空间，得 2 个正交单位方向 U=(u1,u2)。
- 零分布：置换配对（P3k N1 机器，n=200），每零样本同管线得 null 平面 → null 统计量同构。

## 2. 主判 M1：属性载荷（eta²）

- 对每层 L、每臂 a∈{color, combined}：66 item 的平面坐标 p_i = X_c[i]·U（2 维）。
- 属性集：color(11)/size(3)/texture(2)/noun(10)，eta² = 1 − SSE/SST（类均值 ANOVA，
  两维坐标合并：eta²_2d = 1 − Σ_k SSE_k / Σ_k SST_k）。
- 层内跨臂取均值。零分布：臂内置换属性标签（保持类计数），n=200。
- 门：max_attr adj = (eta²_real − null̄)/null_sd ≥ 3 且在 L20 与 L39 两层同属性过门。

## 3. 次判 M2：unembedding 词元组投影（描述性+门）

- W_U=lm_head（fp32 mmap）。组：colour(11 色词)/noun(10)/size(3)/texture(2)/
  format(' Question',' Answer',' is',' a',' The',' object',' What',' color')/punct(':','?','.')。
- 统计量：组内 token 行单位化后与 u1,u2 平均 |cos| 的组均值，相对随机 1000 词元基线的
  富化倍数。
- 零分布：null 平面同统计量。门：format 组富化 adj ≥ 3（两层）→ FORMAT-CARRIER。

## 4. 判决

- M1 两层同属性过门 → **ATTRIBUTE-CARRIER-{attr}**（主平面由该属性组织）。
- M1 未过而 M2 过 → **FORMAT-CARRIER**（主平面载句式/词元几何而非内容属性）。
- 均未过 → **UNRESOLVED**（D16 如实并列各属性 adj）。

## 5. 工程纪律

- selftest 必含：①eta² 恒等式与强属性/无属性合成场景；②置换零分布同构性；
  ③投影统计恒等式（已知向量）；④P3k 机器回归（locked 场景 c1 复现）；
  ⑤W_U 读取形状与往返门（fp32、行单位化）。
- P=Vt[:r] 与 X@P.T 约定全管线一致（P3k 教训）；纯虚特征值角度用 |Im λ|。
- freeze 后改动重走四段（.bak 留档）；链式每段独立查退出码。
