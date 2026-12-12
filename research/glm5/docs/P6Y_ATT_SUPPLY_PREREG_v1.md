# P6Y_ATT_SUPPLY_PREREG_v1

Phase 3934 — P6y attention 过冲恢复的上下文供能源：same-class 上下文位置供能的类特异性解剖。

## 背景
- P6v（3931）：拔河结构——after-attention supp_AA 为负（A L4=-0.111/B L4=-0.215：attention 把类几何拉到孤立水平之上，过冲恢复）；P6q：FULL 晚窗爬升=恢复非新计算。
- P6x（3933，并行）：MLP 压制载体与方向。本 phase 回答另一半：**attention 过冲恢复的能量从上下文哪些位置来**——供能是否类特异（same-class fewshot 实体），还是位置/内容驱动。
- 描述性+对照设计（供能判定=attention 质量×已知 attention delta 恢复效应三角定位；本 phase 不做选择性 attention 因果消融，留待后续）。

## 设计（A/B 双词表，TRUE_L1 64 行配对口径）
- **材料三臂**（复用 P6x 材料）：
  - **FULL**：自然 fewshot 上下文（query 实体的 fewshot 含同类实体）。
  - **PERM**：fewshot 例子的类标签对 query 随机置换（表面内容分布不变，same-class 位置集合改变；seed=39341 固定）。若供能类特异，attention 应跟随置换后的 same-class 集合（跟随标签非 token 身份）。
  - **BLANK**（参照，P6k 口径）：fewshot 槽空置——供能消失基线。
- **捕获**：blocks {4,8,12}（P6v 过冲峰窗）× 全 head，query 实体 span 位置的 attention 概率质量（softmax 后），按位置组分解：
  - G1=fewshot 中 same-class 实体 token（PERM 臂按置换后标签定义）
  - G2=fewshot 中 diff-class 实体 token
  - G3=fewshot 其他 token（模板/答案词）
  - G4=query 自身 span 与尾窗口
- **指标**：
  - 供能比 ρ = mass(G1)/|G1 tokens| ÷ mass(G2)/|G2 tokens|（same vs diff 实体 token 的归一化注意力比）；
  - head 级 ρ 剖面（32 head×3 层），特化 head 集=ρ top；
  - FULL vs PERM 的 ρ 相关：若 attention 跟随类身份而非 token 身份，PERM 臂 ρ 应对置换后 same-class 集合保持同量级。
- **判决**：
  - **SUPPLY-CLASS-SPECIFIC**：FULL ρ≥1.5（over-uniform=1.0 基准）且 PERM ρ（对置换集合）≥1.5 且 BLANK 供能结构消失（G1 空）；
  - **SUPPLY-TOKEN-DRIVEN**：PERM ρ<1.5（attention 跟随 token 身份不跟随类）；
  - **SUPPLY-DIFFUSE**：FULL ρ<1.5。
  - A/B 双词表分别判决；head 特化集报告（与 P6s L32 五 head、P6k 空位 read 对照，不进判决）。

## 纪律
- 全局固定 pad（P6h prepare_fixed）；BPE 跨字合并 span 口径（P6k 教训）；PERM 置换在行级固定（同一 seed 落盘可复现）；捕获自检门：attention 概率行和=1（±1e-4）+ 状态量 std>0/范数>5；ρ 基准=均匀 1.0，门 1.5 跑前固定；GPU 后台+stdout 落 .txt。
