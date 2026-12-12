# P4002 / E1a 预注册：Gemma Scope resid_post SAE 接入——类几何行业坐标（Q1）+ 首内容位特征集中（Q2）

## 目的

引擎 A（字典学习）首次接入：用 Gemma Scope 2 现成 SAE（零训练）在 gemma-3-4b-it 冻结材料上建立行业特征坐标，检验 G 构件（类几何 R 分量）在 SAE 空间是否保留，并记录首内容位巨放电的特征集中形态。Q3（两账第三度量，需生成端）挂账 E1b，本 phase 不做。

## 查重

2026-12-12 02:31 检索 research/glm5/docs：Gemma Scope/SAE 接入仅 3994 方案与 3998 路线图提及（规划轮），无执行记录。零冲突。

## 资产与格式（冻结）

- SAE：google/gemma-scope-2-4b-it，resid_post，层 {9, 17, 22, 29}（repo 全部可用层），width 16k，l0 medium，JumpReLU 架构。
- 本地路径 models/sae/gemma-scope-2-4b-it/（D 盘，已下载 config+params，params 335.7MB/层，float32）。
- 参数：w_enc (2560,16384)、b_enc、threshold、w_dec (16384,2560)、b_dec。编码式（冻结）：
  pre = (x − b_dec) @ w_enc；f = pre · 1[pre > threshold]；重构 x̂ = f @ w_dec + b_dec。
- hook 语义核对方案（不装 SAELens，规避 TL<4 锁）：SAE 输入取本线原生引擎 g_fwd_layer 的 xb_new（块输出残差流 = model.layers.N.output 语义，sandwich 结构下经 post_feedforward_layernorm 加回），与 SAE hook_point_in 语义一致；**逐位等价门以重构质量代替**（无行业引擎可对拍，用 G-S 门替代 3970 等价门，如实登记降级）。

## 材料

- Q1：p6c_isa_expanded.build_rows() 全量（64 实体 × 4 L1 类，1088 行）；读出位=cat span 末 token（cat_spans_of）；带 BOS。
- Q2：NEUTRAL n=32，带 BOS（bos_batch_prep），读出位 pos1（首内容位）/pos2/pos3。
- 捕获：resid_post xb（4 层）。

## 臂清单（零 CE 臂，纯捕获+编码）

capture 6：Q1 四层 cat 位 / Q2 三位四层；SAE 编码 4 层；重计算零前向。

## 门（冻结）

- G-S 重构门（每层）：‖x−x̂‖/‖x‖ 中位数 ≤ 0.9。任一层 >0.9 → 该层标 'sae_mismatch'，该层全部下游门作废记分支（如实登记：无行业引擎逐位对拍条件，降级为重构门）。
- Q1 门（每层独立评估）：行级最近质心分类（leave-one-entity-out），SAE 空间 acc ≥ 置换零分布 95 分位（实体级标签重排，N=500）**且** acc_sae ≥ acc_raw − 0.05。raw sanity：acc_raw ≥ 0.6，否则该层记 'no_raw_geometry'（Q1 该层变分支记录）。任一层双条件过 → Q1 PASS（过门层位本身是发现）。
- Q2（分支记录，无硬门）：每层记 conc_top16 = top16 特征激活 / 总激活（L1）于 pos1/pos2/pos3；预测方向 pos1 ≫ pos2（LeCun 单主导特征值→少数 latents）；反向则记 'distributed_first_token' 分支。
- 特征一律记 E1 级证据，不默认因果身份（3981 教训镜像适用）。

## 纪律

selftest：编码算术（小张量手算 JumpReLU）、质心分类算术、置换计数、cat span 索引、BOS pos 映射。freeze 多哈希当场复制；smoke 核对形状与臂清单；改动重走四段。
