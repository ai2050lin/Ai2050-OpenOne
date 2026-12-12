# P4003 / E1b 预注册 v1：SAE 特征消融因果谱——两账脱钩的第三种度量（Q3）

## 问题（E1 三问之 Q3，原始定义）

SAE 特征能否分离损失账/内容账？（两账脱钩的第三种度量；路线图门：比值 ≥2）

## 设计（冻结）

- 模型：本地 gemma-3-4b-it（kv_bf_gemma3.Engine，34 层，BOS=2）。单模型单卡串行。
- 材料：p6c TRUE_L1 行（main=64 行，smoke=每类 2 实体共 8 行），BOS 前置。
- 消融层：resid_post 层 29（P4002 recon 0.240、类几何最强）。若本材料上 NAT 重构 recon_med > 0.9 → 切 L17 并记 branch 层切换。
- 消融式：x' = x − f_k(x) ⊙ d_k，对全部有效位置施加；消融后仅重算块 30..33 与 logits。
- 管线自检（main 内）：块 30..33 从 L29 输出续算的 NAT logits 必须与整链前向 logits 逐位一致（atol 1e-3）。
- 特征池（防泄漏）：仅用 NAT 前向统计——f 于 L29 全行全位编码；mass_k=Σ|f_k|；池=mass 前 96 + RAND32（seed=20261212，从有激活非 top96 中抽）。消融结果不参与选池。
- 损失账：CE_row = 有效 next-token 位置的平均 CE；dCE_k = mean(CE_abl) − mean(CE_nat)。
- 内容账：答位（行末 token 预测位）argmax 翻转率 flip_k = #{argmax_abl ≠ argmax_nat}/n；NAT 命中率（答='是'）记录不作门。

## 门（冻结）

1. CE-set = |dCE| 前 16；FLIP-set = flip 前 16（限 flip≥0.05，合格 <4 → branch no_content_features，Q3 记失败）。
2. 噪声地板：RAND32 的 max|dCE| 与 max flip。须 CE-set 榜首 |dCE| ≥ 2×NF_ce 且 FLIP-set 榜首 flip ≥ 2×NF_flip，否则 branch noise_dominated。
3. 分离 PASS 须双向同时：mean_flip(CE-set) ≤ 0.5×mean_flip(FLIP-set) **且** mean|dCE|(FLIP-set) ≤ 0.5×mean|dCE|(CE-set)——两方向比值 ≥2；仅一向成立 → partial_separation；双不成立 → coupled。
- SAE 特征一律 E1 记账，不默认因果身份。

## 纪律

selftest：消融算术精确性（消融后重编码 f_k≈0）、CE 对照手算、翻转逻辑、排序确定性、池独立性断言。freeze 当场复制；smoke 核对 NAT 管线逐位一致 + RAND 噪声地板非退化；改动重走四段。范围注记：本 phase 不含生成步时序（T 轴留 T3）；答位单点读出为内容账操作性定义（AGENTS 4.10：区分信息在答位前已全部出现，读出位合法）。
