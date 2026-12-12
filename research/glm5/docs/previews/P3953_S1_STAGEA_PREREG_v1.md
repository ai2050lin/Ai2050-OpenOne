# P3953 预注册：S1 Stage-A 四臂重构（词长门 G2，L2/L4 类几何生死判决）

## 背景
S0（3952）G1-PASS 定案：巨激活仅位置 0、其余真实位置 <0.0002%V。剩余核心问题（3950 提出）：
**eta²(1/len|class) A=0.53/B=0.62 的「词长伪影」与「L2/L4 类几何是真实内容信号」如何分割**。
S1 把实体从位置 0 挪走（中性前缀臂），直接测量类几何是否保留。

## 臂（全部 64 实体/行，A/B 两词表，共 10 次前向）
1. **ISO0**：裸实体（基线，旧口径含 pos0，复现 r_iso0 L4 0.51/0.58、L2 0.39/0.40）。
2. **NP16/NP32/NP64**：中性前缀（固定句「今天天气很好，人们正常工作和生活，街道上十分热闹。」
   重复截取，decode→encode roundtrip 断言精确 N token）+ 实体。实体逻辑位置 ≥N，pos0=前缀首 token。
3. **NP32-RAND（对照）**：随机 token 序列（词表采样非特殊 id），长度分布逐行匹配实体 len，
   标签随机配对——类几何真基线，预期 NC acc≈chance(1/16)。

## 捕获
- L4 HH #8833+家族 top-16 逐位置（复用 S0 口径，float32）。
- L2/L4 attention 后残差（pp）全场 → 实体 span-mean 向量（n,4096）float16 落盘（派生统计可重算）。
  ISO0 臂 span=全 token（含 pos0，旧口径）；NP 臂 span=实体位（不含 pos0）；RAND 臂 span=全部。

## 量与口径（与 3950 audit 一致）
- eta2_cls = r_between(表示, labels)（多维类间平方和占比，p6ag.eta2）。
- **词长上限 eta_len = r_between_scalar(1/len, labels)**（3950 口径；A=0.5321/B=0.6189，跑前仅依赖词表分布，脚本内重算）。
- NC acc：p6ag 分层 2 折（SEED=39451）。

## 门 G2（跑前固定）
- **G2a（类几何保留·主门）**：NP32 的 NC acc（L2 与 L4 各测）≥ NP32-RAND acc + 0.15。
- **G2b（超词长类信息）**：NP32 的 eta2_cls − eta_len ≥ 0.05（L2/L4 至少一层；两层都过则强通过）。
- **G2c（#8833 位置）**：NP 各臂实体位 #8833 median|v| < 5%V 且 pos0 ∈ [0.9V, 1.1V]。
- **G2d（剂量稳定）**：|acc_NP16 − acc_NP32| < 0.1 且 |acc_NP64 − acc_NP32| < 0.1（L2/L4 各层）。
- **判决**：G2-PASS = a∧b∧c∧d ⇒ 「L2/L4 类几何=真实内容信号」升级定案 + 词长伪影=位置 0 专属。
  G2-PARTIAL 列出失败子门；若 a 且 b 双败 ⇒ 类几何也依赖位置 0 ⇒ 触发类几何线大重审（预先声明）。

## 已知限制（预注册声明）
- 64 行 16 类 2 折小样本，acc 噪声 ~±0.1；G2a 门 +0.15 已含此噪声预算。
- ISO0-excl-pos0 口径对 len=1 实体无定义（60.9%/29.7% 行），故不作为基线；基线用 NP32-RAND 对照。
- 中性前缀不含 16 类名词与任何实体词（构造后人工核对+脚本断言）。

## 陷阱清单（继承）
- 左填充真实列=width-len 起；rope pos pad 列=0；float16 全场仅落盘派生 span-mean。
- capture 接口同时支持文本 prompts 与直接 ids（RAND 臂）；roundtrip 断言进 selftest。
- 门判定函数自测用例进 selftest；smoke 臂裁剪时判决段 SMOKE-SKIP。

## 预算
10 前向 × 64 行 ×（L≤4 循环 + L2/L4 全场捕获），GPU ≈10min；落盘 span-mean 向量 ≈25MB。
