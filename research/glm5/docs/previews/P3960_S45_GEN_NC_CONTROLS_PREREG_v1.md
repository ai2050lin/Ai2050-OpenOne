# P3959-S4.5 预注册（P3960）：生成位类几何的三重控制实验 v1

取号 3960（2026-12-11 11:40，memo_phase.py）。前置：P3959（S4）定案 top4 独占收益、
生成位 NC L2=0.2188（3.5×chance=0.0625）过门、L4=0.1719 败门；3959 诚实边界挂账三项：
①实体复述基线未分离；②span-mean 跨 24 步平均，逐步衰减未解析；③仅 greedy，无温度维度。
本轮逐一闭合。

## 1. 科学问题

1. **Q1（复述伪影）**：3959 生成位 NC 0.2188 中有多少是「生成文本复述实体词」的
   字面伪影？若排除复述行后 NC 仍显著高于 chance → 类几何=真实内容信号在生成位的
   持续性定案；若塌到 chance → 3959 G5c 判读改写。
2. **Q2（时间结构）**：类几何沿生成视界如何衰减？3959 只测了 24 步均值。
3. **Q3（温度稳健）**：KO16 的 81% 轨迹改写率是否只是 greedy 的脆弱性？在共同随机数
   （CRN）同噪声采样下，特异转向效应是否保持？

## 2. 设计

复用 p3959 机件：`generate/_forward_hh/capture_full/transfer_nc/span_of/make_prefix`、
`p3953` 材料、`p3955.loss_forward`（pos0 修正版）、`p3952.load_family`（真实 ID 8833）。

### R1 复述分离（Q1）
- 材料：NP32+实体 16 行（同 3959，A 词表）；质心=实体 span（L2/L4）。
- 生成：greedy 24 步 NAT 与 KO16（复现 3959 臂）。
- 复述判定：生成段 token 序列包含某实体完整 token 序列 → 该行记复述行。
- 度量：分层 NC——restated 行 / non-restated 行分别算 transfer_nc（L2、L4）。
- 无实体对照臂：中性前缀（无实体）4 行变体生成，取生成位向量对 16 质心的
  **最大余弦均值**，与有实体组的最大余弦均值比较（分布级，无真标签不算 acc）。

### R2 逐步衰减曲线（Q2）
- 从 NAT/KO16 生成后完整序列一次性 capture_full（因果一致：位置 t 向量只依赖前缀）。
- 逐步 NC：生成位 j（0..23）各取 16 行该列向量 → transfer_nc_j（质心不变）。
- 曲线 = [NC_j for j in 0..23]，报 L2/L4。

### R3 CRN 温度采样（Q3）
- 臂：NAT-T0.7 / KO16-T0.7 / KO16RAND-T0.7（随机 16 神经元，能量序 64+ 池）。
- 采样：softmax(lg/T) + 共享 Gumbel 噪声后 argmax；噪声由相同 seed 的 rng 每步按
  相同顺序 draw（(n,V) gumbel）→ 三个臂与 NAT-T0.7 共享同噪声流（CRN）。
- 度量：div（同噪声下与 NAT-T0.7 的分歧率/首分歧步）、gen_ce（干净模型）。

## 3. 门（跑前固定）

- **G6a（复述分离，核心）**：non-restated 行 L2 NC > chance + 0.15；且
  restated L2 NC ≥ non-restated L2 NC（复述贡献方向性）。无实体最大余弦 <
  有实体最大余弦 − 0.02。
  - 若 non-restated 行数 < 4 → G6a = INDETERMINATE（样本不足如实登记，不作判决）。
- **G6b（衰减）**：L2 曲线 mean(step0-7) − mean(step16-23) > 0.05，或
  spearman(step, NC) < −0.4。
- **G6c（温度特异）**：KO16-T0.7 div_frac − KO16RAND-T0.7 div_frac > 0.3；
  且 KO16-T0.7 div_frac > 0.5。

## 4. 预期与后果

- 预期：G6a PASS（类几何非纯复述；3959 结论保）、G6b PASS（衰减）、G6c PASS
  （特异转向稳健于温度）。
- 失败后果：G6a 失败 → 3959 G5c 判读降级为「生成位类几何=复述伪影」，L2 类几何
  定案范围收缩到教师强制位置；G6b 失败 → 曲线平坦本身也是发现（持续性不衰减）；
  G6c 失败 → 81% 改写率标注为 greedy 特异。

## 5. 修正注记（freeze v2，2026-12-11 11:52 smoke 暴露）

- smoke 暴露 p3959 `capture_full(ids_list=...)` 复用 OK，但无实体臂前缀需 4 个
  不同变体（同串复制会 16 行同序列）；改为 prefix + 4 个不同中性衔接词。
- CRN 噪声 flow：三臂各自独立 rng 实例同 seed；draw 顺序 = 每步一次
  `rng.gumbel(size=(n,V))`，与生成步一一对应——NAT 臂也走同一采样路径保证噪声流
  对齐（greedy NAT 臂不 draw）。
- KO16RAND 神经元池固定 seed 39601，预注册即冻结集合。

## 5. 修正注记（freeze v2，2026-12-11 12:10 诊断定位）

- **transfer_nc 子集标签错位 bug**：p3959 的 transfer_nc(A=Xtr, B=Xte, y) 从 A 按 y
  分组造质心，隐含假设 len(y)==len(A)（y 同时是 Xtr 与 Xte 的行标签）。全体调用
  时恰好对齐（p3959 数字 0.2188/0.1719 经诊断逐位复现，**3959 结论无恙**）；子集
  调用时 y 只有子集标签 → 质心分组按 0..len(sub)-1 序号错位映射到 Xtr 全体行，
  质心被污染 → 分层 NC 塌到 chance（假 G6a 失败）。修复=transfer_nc2（显式
  ytr/yte），诊断复算加权后确认一致。
- **G6b 判读预修正**：v1 main 的逐步曲线（修复无关，transfer_nc 全体调用对齐）
  显示 step NC 平坦（mean≈0.16, drop=0.025<0.05, rho≈-0.2）——若 v2 main 复现，
  G6b FAIL=「生成位类几何不沿视界衰减」，本身是发现（3959 的 L2 过门判读保留，
  衰减预期错误）。
- KO16RAND 集合 seed 39601 已在脚本内重生成，与预注册一致。

## 6. 预算

5 个生成 run（greedy×2 + T0.7×3）× 24 步 × 16 行全前向 + capture×4 + 无实体×1
≈ GPU 15-20 min。A 词表单侧（3959 已证 B 词表 KO 复制 |差|=0.0018，本轮不重复）。
