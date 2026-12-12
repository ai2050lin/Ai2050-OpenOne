# P3952 预注册：S0 逐位置裁决实验（#8833+家族逐位置谱，门 G1）

## 背景
P3950 审计 + P3951 复核确立「位置 0 巨激活混淆」：p6*.py 全部 `add_special_tokens=False`
⇒ 位置 0=首 token，ISO0 等臂实体在位置 0；单参数模型（V_A=556.7 / V_B=552.6，
V=obs_mean/mean(1/len)）预测「仅位置 0 以 V 放电、span-mean=V/len」，全锚点命中。
但 3950 只测了 **span-mean 谱**——**从未直接测过逐位置激活**。S0 用一次逐位置捕获直接裁决。

## 臂与材料（全部复用冻结材料，零新材料）
- ISO0：`p6x.true_material(p6cA/p6hB)['iso']`，A/B 各 64 实体（裸实体，位置 0）。
- FULL：同上 `['prompts']`，A/B 各 64 行（fewshot 提示，实体在位置 ~36，位置 0=提示首 token）。
- xtask：`p6k.build_rows(False)` STD 臂 64 行（自然语句，位置 0=句子首 token）。

## 捕获
L4 MLP hidden（p6ag 同款前向骨架，左填充、答案/实体位按真实 token 列），
逐位置（不 span-mean）记录 #8833 + 该词表家族 top-16（p6af V2 concentration top_idx[:16]，
含 8833）共 16 个神经元的原始值 + 真实/填充掩码。

## 门 G1（跑前固定，V_A=556.7 / V_B=552.6，容差 ±10%）
- **G1a（ISO0 pos0=V）**：ISO0 位置 0 的 #8833 median ∈ [0.9V, 1.1V]，A/B 各测。
  A∈[501.0, 612.4]；B∈[497.3, 607.9]。
- **G1b（其余真实位置静默）**：6 臂（ISO0/FULL/xtask × A/B）中真实位置 ≥1 的 |v|：
  median < 0.05V 且 q90 < 0.25V（逐臂）。
- **G1c（FULL 位置 0 也有巨激活=内容无关性）**：FULL 位置 0 的 #8833 median ∈ [0.9V, 1.1V]，A/B 各测。
- **判决**：G1-PASS = G1a∧G1b∧G1c 全过；任一子门部分过 = G1-PARTIAL（列出哪个）；任一全败方向 = G1-FAIL。
- **后果（预注册）**：G1-PASS ⇒ 3950 降级清单整体结案（位置 0 臂数字归因分词器伪影），
  S1 臂集裁剪为最小验证集；G1-FAIL ⇒ 按位置重定义混淆范围，S1 重新设计。
  **S0 结果入 ledger 前不得启动 S1。**

## 家族 top-16（描述性，不设门）
逐神经元位置 0 median 报表；检验「家族=位置 0 驱动」是否与「#8833 主导（top1 能量 96.8%）」相容。

## 描述性附加（不进判决）
- 填充列值谱（左填充 pad 列 rope pos=0 且 attention 全掩——若也巨激活则进一步支持 rope 位置驱动）。
- V 臂间稳定性：xtask/FULL pos0 median vs V（±10% 内为 3951 修正 3 的预注册门旁证）。
- FULL pos0 首 token 文本身份记录。

## 陷阱清单（继承）
- 左填充答案/实体列 = width-len 起；逐位置索引用 vb 掩码判真实列，禁 `ans=vb.sum(-1)-1` 类列外推。
- rope pos：`(vb.cumsum(-1)-1).masked_fill(~vb, 0)`——pad 列 rope pos=0。
- read_vecs 不用（本实验不读出）；float32 逐位置存储（非 float16）。
- 门判定函数自测用例（合成数据）进 selftest；smoke 臂缺集时判决段 SMOKE-SKIP 惯例。

## 预算
512 行 × 1 次前向/臂（6 臂）≈ GPU 8 分钟；单卡 16G；存储 (n,width,16) float32 <10MB。
