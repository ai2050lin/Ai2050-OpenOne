# COLOUR_P2F_PYTHIA_GEOPROBE_PREREG_v1 (Phase 3825)

## 背景与问题
嵌入行方向已被否定（C5 E-12、P2a 同口径复现）。P2d/P2e 把链振荡定位到**发射位「'\n' vs 色词 logit 竞争」**（ρ=−0.986），但这是行为/分布层证据。本轮重设计几何探针：发射位（prompt 末位，emission 前）**残差流隐态**中 taught 色是否线性可读？谷/峰间几何是否随行为振荡？

- H1 GEOMETRY-FLAT：谷/峰探针精度均高且平坦，行为振荡不伴随发射位几何重组——几何不是瓶颈，门在下游发射竞争。
- H2 GEOMETRY-TRACKS：探针精度随行为共变（谷塌峰起）——发射位几何本身重组，「几何≠计算」在读取-发射位需限定语。
- H0 NULL-GEOMETRY：发射位隐态不含 taught 色线性信息（≤洗牌零假设）。
- 附带剖面：103000 型深谷 other token 身份、跨 ckpt 探针迁移（几何是否随训练旋转）、层剖面 L6 vs L12。

## 设计（CPU，pythia-160m，与 GPU 零冲突）
- 材料：P2b.build_cases() chain1 32 案例（与 P2b/c/d/e 逐位同源），std_teach 问句臂（行为失败位）。roundtrip 32/32 硬门。
- ckpt：预注册冻结自 P2c 归档分类——谷 main? 否：谷=step96000/step101000/step103000，峰=step104000/step106000，main=中间锚（共 6）。
- 采集：每 ckpt 每案例 1 次前向（output_hidden_states=True），取 L6（中）与 L12（末）末位隐态；同前向记录末位 top-5 token（深谷身份剖面）+ 贪心 4 步计分（行为锚）。
- 探针（主终点）：**LOO 最近质心**（11 类 taught 色，欧氏距离，PCA-8 子空间；PCA 逐折在 31 点上重拟合避免泄漏）。次终点：原始空间余弦最近质心（无 PCA）。
- 零假设基线（R-MET-29/30）：taught 标签洗牌 200 次 LOO，报 p95。
- 特异性对照：cont_wo 臂（无教学 prompt：filler+"The B is"）同探针——几何应塌至零假设（内容=上下文教学而非参数先验）。
- 层剖面：L6 vs L12（无门）。
- 跨 ckpt 迁移（无门）：main 质心模型余弦最近邻测各 ckpt。

## 门序
1. 技术门：roundtrip 32/32；行为锚=贪心复算 ok 数逐 ckpt 匹配 P2c 归档 chain1_std ok 数（7/0/1/1/9/15），否则 TECH-FAIL。
2. 主判（L12/std_teach，6 ckpt）：
   - NULL-GEOMETRY（D7）：≥5/6 ckpt 探针 acc ≤ 洗牌 p95。
   - GEOMETRY-FLAT-BEHAVIOR-OSCILLATORY（E1）：谷均值探针 ≥0.60 且 |谷−峰|<0.10 且行为谷峰差 ≥0.25。
   - GEOMETRY-TRACKS-BEHAVIOR（E2 线索）：Spearman(探针 acc, 行为 acc) 跨 6 ckpt ≥0.70 且谷探针 < 峰探针−0.15。
   - MIXED-PARTIAL（D16）：其余。
3. cont_wo 特异性对照塌至 ≤洗牌 p95+0.05 为探针有效性佐证（不作主判门）。

## 功率（D19/D23 如实并列）
n=32、11 类 LOO，chance=1/11≈0.091；acc 比例 MDE≈0.17。门 0.60 远离 MDE；谷−峰 0.10 差在 MDE 边缘——平坦判据若落 0.10-0.15 区间按 D16 如实报。

## 判据纪律
分布形状+零分布倍数（禁绝对差阈值于零假设比较）；探针 acc 与洗牌 p95 的倍数入报。D24：预测>剖面>点陈述。E 记账：E1 剖面 E+1（若出 GEOMETRY-FLAT/TRACKS）；NULL/D16 不占。

## 副报（无门）
1. step103000/96000/101000 末位 top-5 token 表（other 身份）。
2. main→各 ckpt 质心迁移矩阵。
3. L6/L12 探针对照。
4. 探针 acc 与 P2e nl−color gap 的 Spearman（几何 vs 发射竞争强度）。

## 产物
tests/gpt5/result/unaided_colour_p2f_pythia_geoprobe/{report.json, scan_results.jsonl, states.npz}
