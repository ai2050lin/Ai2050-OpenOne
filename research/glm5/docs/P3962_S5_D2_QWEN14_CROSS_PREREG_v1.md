# P3962 S5/D2 预注册：Qwen3-14B 跨模复现（pos0 偏置场三预测 P1-P3）[2026-12-11 12:50]

## 冻结范围
- 脚本：`tests/gpt5/p3962_d2_qwen14_cross.py`（freeze sha256 见 report）；引擎：`tests/glm5/kv_bf_qwen14.py`（W4 线已验证，本轮不改）。
- 模型：`models/hf/Qwen3-14B` bf16 层流（40 层 × 5120，40/8 GQA，head_dim 128，inter 17408，untied lm_head）。单模纪律：GLM4-9B 不并发。
- `add_special_tokens=False` 全程（3950 纪律：位置 0 = 首 token）；左填充 pos 判据一律 `(pos==0)&vb`；答案/读出位 = width-1。

## 查重回执
MEMO 中历史 Qwen3-14B 实验（Phase 2990、3092-3106、3428-3460 等）均为颜色绑定 B26/H36 线与前端回放，无 pos0 偏置场/COMPENSATED-SINK 跨模复现，可新增。

## 材料（跨模复用 GLM 冻结材料，仅换 tokenizer）
- M1 = `p3954.NEUTRAL` 32 句中文中性文本（逐字固定）。
- M2 = `p6cA` is-a 词表 A 32 实体（`true_material` 的 iso 列表）+ `p3953.NP_SENT` 32 token 中性前缀（Qwen3 tokenizer 重编码，roundtrip 断言）。
- M2-RAND = 长度匹配随机 id（排除特殊 token 前缀 `<|`）。

## 预测（P3961 冻结，方向性门，量级不限）
- **P1（pos0 巨激活存在）**：存在层 L*，其 MLP 中间单元在位置 0 的平均放电相对其余位置显著巨化。
- **P2（KO 有益）**：KO 该家族后自然文本 loss 下降（量级不限——COMPENSATED-SINK 预测）。
- **P3（内容转向偏置场）**：KO 臂生成轨迹改写率显著高于随机 KO 对照。

## 选择规则（冻结，发现性，P2/P3 为方向性后果门）
- 扫描层 0-11。选层规则：L* = argmax_l max_j p0_mean[l,j]，p0_mean 取 **M2（ISO0，实体独占句首）** 材料（对齐 3952 ISO0 锚点协议）；M1/M2-RAND 为确认材料。
- top16 = L* 层按 p0_mean 降序前 16；top4 = 前 4；RAND 池 = L* 层 p0_mean 排名 ≥64 的单元随机抽 16（seed 39621）。
- 选择污染声明：单元选择与 P2 使用同一中性/实体材料（发现性）；缓解 = RAND 对照臂 + 方向性门（不设量级阈值）+ P3 生成材料与选择材料不同（NP32 前缀+实体生成）。

## 门
- **G-P1**：(a) L* 层 top 单元 ratio = p0_mean/(rest_mean+1e-4) ≥ 10 在 **M2 与 M1 两种材料**同时成立；(b) max p0_mean ≥ 100 至少在一种材料成立。报告 top8 单元逐逻辑位置谱（桶 0 / 1-3 / 4-15 / 16+，M2 与 M2-RAND）。
- **G-P2**（M1 32 句 teacher-forced CE，KO 在 L* 全位置清零）：(a) d(KO4)<0 且 d(KO16)<0；(b) |d(KO16-RAND)|<0.02；(c) d(KO16) < d(KO16-RAND) − 0.01。
- **G-P3**（NP32+实体 32 行，greedy 24 新 token，KO 每步施加）：(a) div_frac(KO16) − div_frac(KO16-RAND) ≥ 0.25；(b) div_frac(KO16) ≥ 0.5；(c) div_frac(KO16-RAND) ≤ 0.4；(d) gen_ce(KO16) ≤ gen_ce(NAT) + 0.05；(e) distinct-2 全臂带内（NAT±0.10）。

## 精度对照
NF4（Qwen3-14B-bnb-nf4）对照：本机缺 bitsandbytes，本轮**设计顺延**（bf16 层流为原生精度主通道；NF4 只影响量化噪声不影响方向性预测，顺延不改变裁决逻辑）。

## 失败动作
- 任一门失败 ⇒ 该预测记 FAIL 并按 3961 预案降级：「复现失败 ⇒ 图景为 GLM4-9B 特异」；全过 ⇒ Stage-D 跨模账目闭合。
- 预算：预计 <40 min（层流引擎每前向流式读 ~24GB）；超 3 小时须先暂停申请授权（AGENTS.md 13 条）。
