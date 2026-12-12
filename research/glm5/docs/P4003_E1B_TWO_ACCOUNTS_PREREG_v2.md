# P4003 / E1b 预注册 v2：SAE 特征消融因果谱——两账脱钩的第三种度量（Q3）

## 问题（E1 三问之 Q3，原始定义不变）

SAE 特征能否分离损失账/内容账？（两账脱钩的第三种度量；路线图门：比值 ≥2）

## v2 改动（smoke 驱动 + 答位诊断）

1. **答位诊断（main 前向实测）**：NAT 答位全词表 argmax 是格式 token `'\n'`（logit 17.3），'是' 为最高内容 token（14.1）——格式层与内容层在答位分离（与 COMP-SINK/两账思想同构）。v1 的 flip 用全词表 argmax 会测格式层噪声；v2 内容账改为**二元内容判定**：答位 {是,否} 二选一（logit 比较），flip = 消融后二元判定翻转率。全词表 argmax 翻转另记 fflip（描述性，不入门）。
2. **ang 传递 bug**（smoke v1 抓出）：pass B/abl_stats 漏传 rope 角度，修正。
3. 工程教训登记：heredoc 补丁 `open('w', newline='\\n')` 非法值在截断后抛错导致主脚本清空——由 freeze 副本恢复（freeze 当场复制纪律再次救场）。

## 设计（冻结，其余同 v1）

- 模型：本地 gemma-3-4b-it；材料 p6c TRUE_L1（main=64 行，smoke=8 行），BOS 前置。
- 消融层：resid_post 层 29，x' = x − f_k ⊙ d_k 全部有效位置，重算块 30..33 + logits；管线自检（续算 vs 独立整链前向 max|Δlogit| < 1e-2）。
- 特征池（防泄漏）：仅 NAT 统计——L29 全行全位编码，mass 前 96 + RAND32（seed=20261212，active 非 top 抽样）；消融结果不参与选池。
- 损失账：dCE_k = mean(CE_abl) − mean(CE_nat)，CE = 有效 next-token 位平均。
- 内容账：flip_k = 二元判定（是/否）翻转率；NAT 二元命中率与格式 argmax='\\n' 占比记录。
- 门（冻结）：CE-set=|dCE| 前 16；FLIP-set=flip 前 16（限 flip≥0.05，合格 <4 → no_content_features 分支）；噪声地板 RAND32 max（双向 ≥2×，否则 noise_dominated）；PASS 须双向 mean_flip(CE-set) ≤ 0.5×mean_flip(FLIP-set) 且 mean|dCE|(FLIP-set) ≤ 0.5×mean|dCE|(CE-set)；仅一向 → partial_separation；双不成立 → coupled。
- SAE 特征一律 E1 记账；不含生成步时序（T 轴留 T3）；答位区分信息全部在前缀（4.10 合法）。

## 纪律

selftest：消融算术、JumpReLU 公式、CE 手算（ln4）、翻转逻辑、排序确定性、池独立性。freeze 当场复制（本次已实证其救场价值）；smoke 核对管线一致性与噪声地板；改动重走四段。
