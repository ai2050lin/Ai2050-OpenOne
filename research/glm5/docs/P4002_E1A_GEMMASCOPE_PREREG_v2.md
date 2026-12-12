# P4002 / E1a 预注册 v2：Gemma Scope resid_post SAE 接入——类几何行业坐标（Q1）+ 首内容位特征集中（Q2）

## v2 改动（smoke 驱动，改动重走链）

v1 smoke 抓出两处设计错误，修正后重走四段：
1. **perm_null 退化**：v1 对类名做双射重排——分区不变导致 acc 恒等（null_mean=null_p95=acc 逐位相等）。v2 改为**实体级标签重排**（实体→标签指派 shuffle，类大小保持），分区改变，null 有效。
2. **Q1 读出位-标签混淆**：cat 词位状态编码 cat 词身份，与实体真类在 FALSE 行冲突（AGENTS 4.10）。v2 改为**仅 TRUE_L1 行**（cat 词=实体自身类，读出位与标签一致）；材料=64 实体 × TRUE_L1 = 64 行，16 实体/类（v2 勘误：原写 128 行系 v1 计数笔误带入，TRUE_L1 每实体仅 1 行）。
3. L22 recon 0.983>0.9 → sae_mismatch 分支维持（v1 门不动）。

## 资产与格式（同 v1 冻结）

SAE：google/gemma-scope-2-4b-it resid_post 层 {9,17,22,29} width 16k l0 medium，JumpReLU；本地 models/sae/gemma-scope-2-4b-it/（D 盘）。
编码式：pre=(x−b_dec)@w_enc；f=pre·1[pre>threshold]；x̂=f@w_dec+b_dec。
不装 SAELens（规避 TL<4 锁）；输入=本线 g_fwd_layer 的 xb_new（块输出残差流）。

## 材料

- Q1：p6c build_rows() 的 TRUE_L1 行（64 行，4 L1 类 × 16 实体）；读出位=cat span 末 token；带 BOS。
- Q2：NEUTRAL n=32 带 BOS（bos_batch_prep），读出位 pos1/pos2/pos3。

## 门（冻结）

- G-S 重构门（每层）：‖x−x̂‖/‖x‖ 中位数 ≤0.9，超限层标 sae_mismatch、下游门作废记分支。
- Q1 门（每层独立）：行级最近质心 LOO 分类；acc_sae ≥ 实体级置换零分布 95 分位（N=500，v2 修正版）且 acc_sae ≥ acc_raw − 0.05；raw sanity acc_raw ≥0.6 否则 no_raw_geometry 分支。任一层双过 → Q1 PASS。
- Q2 分支记录：每层 top16 激活集中度 pos1/pos2/pos3；预测 pos1≫pos2；反向记 distributed_first_token。
- SAE 特征一律 E1 记账，不默认因果身份。

## 纪律

selftest：JumpReLU 算术、LOO 质心算术（每类≥2 实体）、实体级置换 null 非退化性（true 分区 acc > 随机重排 acc 的构造验证）、cat span 索引、BOS pos 映射。freeze 当场复制；smoke 核对 null 非退化（null_p95 ≠ acc 逐位）；改动重走四段。
