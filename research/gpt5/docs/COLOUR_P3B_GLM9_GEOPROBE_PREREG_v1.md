# COLOUR_P3B_GLM9_GEOPROBE_PREREG_v1（Phase 3838，跨模型复验家族 D12 第 2/3 轮）

**日期**：2026-12-08 23:12（GPU 轨道，GLM-9B bf16）
**上一轮**：P3a（Phase 3837）GAIN-CARRIES-UNCONTROLLED（E3）——ln 层 gain 载体跨架构主载、定向不可控第三次实例化。P2h（Phase 3827）GEOMETRY-WEAK-STATIC（E1）——pythia-160m 发射位弱几何稳健存在且与行为解耦、跨词集真泛化成立。

## 问题
发射位弱静态几何（存在但与行为解耦）是 pythia 特性还是跨架构规律？GLM-9B（RMSNorm、单 ckpt、4096 维）上 P2h 探针族结论是否复现？这是「几何=被动印记」理论链的跨架构检验。

## 设计（预注册冻结）
- **材料**：C21 归档 questions.jsonl 中 base + conflict-ask-en 两臂共 256 行（与 P3a 逐字同源同序），label=taught（11 色）；特异性对照 label=noun（问题物体名词，类数实测断言 2–64）。
- **状态采集**：发射位（prompt 末位）残差流——L39 末层（主）与 L20 中点（剖面），一次右填充前向双采集，fp32 CPU；WIDTH=192 断言全行 n_tok≤192。
- **主探针**：multinomial logistic（StandardScaler + PCA-16 逐折重拟合，防泄漏），LOO CV（n=256）。零假设：标签置换 100 次 × 同管线 LOO（逐折投影标签无关，一次算毕复用），取 p95。
- **副探针**：①per-arm LOO（n=128×2，各 100 置换）；②跨臂迁移 train base→test conflict-ask-en 及反向（同 ckpt 真泛化——P2h 跨词集迁移的跨臂升级；零假设=train 标签置换 100 次、test 固定）；③L20 中点 LOO（50 置换，剖面）；④noun 特异性探针（100 置换，门：acc ≤ p95+0.05）。
- **解耦检验**：逐案例 probe LOO 对错（0/1）与行为对错（winner 色==taught，0/1）一致率 vs 置换零分布（100 次，p95）；一致率 ≤ p95 判解耦。组级（2 臂×2 帧）probe acc 与行为 acc 的 spearman 作剖面并列（不设门）。
- **技术门**：①γ 语义硬门 'w'（P3a 同款，mis_w<0.1 且 <mis_1pw/10）；②manual rmsnorm+lm_head vs Engine.logits ≤0.15（bf16 ulp 地板，语义由①硬门承担）；③n_tok≤192 全 256 行；④11 类覆盖 pooled min≥5、per-arm min≥2；⑤行为锚：winner_cols == C21 归档 anchor_winner 256/256（smoke 不断言）。

## 判决树（按序）
1. **TECH-FAIL**：任一技术门失败——禁解读。
2. **NULL-GEOMETRY-XARCH**：main ≤ p95 且两 per-arm 均 ≤ 各自 p95——GLM 发射位几何缺席（E 记 NULL，同口径禁再开）。
3. **GEOMETRY-STRONG-LOCKED**：pooled acc ≥0.60 且一致率 > p95——几何与行为锁定（E1 用词=规律；与 P2h 相悖，如实并列）。
4. **GEOMETRY-WEAK-STATIC-XARCH（E1）**：core 5 探针（main + 2 per-arm + 2 迁移）≥4 超各自 p95，且 pooled acc <0.60，且一致率 ≤ p95，且 noun 门过——弱静态几何跨架构存在且与行为解耦（P2h E1 跨架构复验成立）。
5. **MIXED（D16）**：其余。

## 剖面（无门）
L20 vs L39 探针一致性与绝对 acc；迁移率 vs 自身 acc；组级 spearman；probe-错误案例与行为-错误案例重叠计数。

## 账本
本轮 E 集 +1（非 NULL 判决或 NULL 条目，二选一均记账）。家族预算：跨模型复验 D12 第 2/3 轮（P3a 第 1 轮；第 3 轮留给 Qwen3-14B 三角）。

## 硬伤预告
n=256、11 类 LOO 的 MDE≈0.06–0.08（D23 如实并列）；GLM 单 ckpt 无 ckpt 轴，P2h 的 rho(探针,行为) 跨 ckpt 相关在本轮降级为逐案例一致率检验（口径不同，如实并列）；行为对错率若近恒常（base 臂近满对），一致率检验功效退化（剖面并列）。

## 事故记录
（无）
