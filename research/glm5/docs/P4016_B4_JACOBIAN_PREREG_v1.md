# P4016 预注册：B4 Jacobian 基线——单 prompt 一阶算子 J·δ vs C1 多实体拟合，isa 锁箱同台竞争（LRE 移植）v1 [2026-12-12 07:56]

## 0 动机与查重

P4013 行业对位（LRE 线，Hernandez 2023）的借鉴工具 #1：LRE 用**单 prompt 的 Jacobian 一阶近似**构造关系算子 f_R(v)=W_R·v+b_R，与本项目 C1 的多实体差分拟合是同一算子家族的两种构造法。本 Phase 检验：**LRE 式单 prompt 一阶工具是否覆盖 C1**——即 C1 相对 B4 的优势是「多实体拟合携带真实信息」还是「仅协议差异」。

查重：MEMO 无 B4/Jacobian 基线执行记录（grep Jacobian 命中仅方法论边界注记与 P28507 线积分先验）。**先验登记（P28507/P28519）**：一阶 Jacobian 在 Δh/h≈12% 时幅值偏差 43%（corr 0.90）——那是「L34 残差流扰动→logit」的局部传播；本 Phase 的雅可比是「embedding 替换→L34 全网络传播」，非线性路径更长，预期一阶有效性更低。该先验只用于预期管理，不进判决门。

## 1 材料与定义

- 材料：P4007 `materials.json`（sha256 ea80f6a8f8dd3698）。**已于 4007 开封**——本轮无盲考主张；判决门在运行前冻结于本文档。
- 范围：仅 isa 域（attr 域的 Δ 不是单 token 替换诱导，Jacobian 构造不适用，预注册限定 scope）。
- Δ_true(e,g) = h_L34(DL|e|g, R1) − h_L34(E|e|c, R1)；R1 = 类别词位（右对齐 width−2）。
- **δ(c,g) = emb(g) − emb(c)**（fp32，嵌入表行差；单 token 断言见 selftest）。
- **J·δ 定义（twin forward）**：J = ∂h_L34_R1/∂(类别词位 L0 残差) 在**冻结 bf16 前向轨迹**上的解析线性化；正切 fp32 传播（RMSNorm/SwiGLU/softmax 正切公式精确，权重视为 bf16 精确常数）。实现绊线：手写 attention vs sdpa 相对差 ≤1e-2（bf16 kernel 舍入路径差异，L0→L34 累积；T1 实测 4.7e-3）；δ=0→恒 0；2δ→2×（fp32 精确）。
- **B4a（主臂，per-entity）**：J 在每个 lock 实体自身的 E 句轨迹上线性化，预测 = J·δ(c,g)。每对独立，48 预测。
- **B4b（次臂，class-level）**：J 在 fit 实体 E 句轨迹上线性化，预测 = J·δ(c,g) 对该类全部 3 lock 对（每类 1 常数向量，16 预测）——最接近 LRE「单 prompt 构造、迁移应用」的形态。
- **C1（对照）**：4007 口径 fit 实体 delta 作为类算子（从本次 states 重算，同 eval 代码）。

## 2 判决门（冻结）

主度量 μ_cos = 逐对 cos(pred, true) 的均值（P4007 v1.1 定义，同一实现）。

- **G-B4（主门，三分支）**：gap = μ_cos(C1) − μ_cos(B4a)，isa 域 48 lock 对。
  - gap ≥ +0.05 → **C1_WIN**：多实体拟合信息超出一阶单 prompt 响应，LRE 工具不覆盖 C1；
  - gap ≤ −0.05 → **B4_WIN**：LRE 工具覆盖或超越 C1；
  - |gap| < 0.05 → **TIE_COVERED**。
- 次臂 B4b：同口径数字登记，无门（预注册防 cherry-pick：主臂唯一为 B4a）。
- **G-LIN（描述性，无门）**：fit 实体（16）上 cos(J·δ, Δ_fit) 与幅值比 ‖J·δ‖/‖Δ_fit‖ 的分布，与 P28507 先验对位；仅作机制判读。
- 失败后动作：若 C1_WIN，挂账「一阶残差 = 实体锥的何种泛函」；若 B4_WIN/TIE，C1 的多实体拟合协议降级为与 LRE 等价的构造，复合律理论注记更新。

## 3 selftest / smoke 绊线

1. 材料哈希 = ea80f6a8f8dd3698。
2. 全部 isa 类词 c 与上位词 g 单 token（len==1）。
3. twin 线性绊线：δ=0 → max|dh|<1e-6；2δ → max|dh(2δ)−2dh(δ)|<1e-4。
4. twin 前向轨迹 vs capture_states 参考轨迹相对差 <1e-2。
5. smoke 只用 fit 实体（自评口径，门不评）。

## 勘误 v1.1 [2026-12-12 08:00，运行前]

材料核查发现：isa 材料中**类别词 c**（非上位词 g）存在多 token：「哺乳动物」「柜子」各 4 对（fit1+lock3）。全部上位词 g 单 token。

- **主分析范围修正**：排除类别词多 token 的 2 类（isa lock 对 6 个），主分析 = **42 对（14 类）**。理由：B4 的单列注入 δ 在多 token c 上无干净定义（真实 Δ 含整词替换的结构变化），排除优于任意定义。C1/B4a/B4b 均在同一 42 对上计算（同台公平）。
- selftest 断言修正：全部 g 单 token；参与主分析的 c 单 token。
- 边界登记：6 个排除对的行为（C1 口径下）另行登记不计门。
- 勘误在首次 run 之前落盘（材料 4007 已开封，本轮判决门尚未运行，符合「开封后不得用于调参」纪律——门参数未变，仅范围按预注册自查修正）。
