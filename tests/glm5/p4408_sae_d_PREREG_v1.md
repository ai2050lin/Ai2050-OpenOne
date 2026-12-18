# P4408 PREREG v1 — SAE D 段：qwen3-1.7b 参考字典管线验证（TopK SAE 自训装置）

冻结时间：2026-12-17 01:08 ｜ GPU：中量（~1h，流式采集+训练） ｜ 目标相位：P4408 ｜ 提案依据：p4318_sae_config_proposal.md D→C 链之 D 段

## 定位声明（诚实边界）

- **D 段=管线验证非正式字典**：语料为在盘窄域（lang_bench 题库+iso_corpus 合成句+logic_core+HF mmlu 缓存文本字段，~11-25MB chars ≈ 5-12M token），非 50-200M 通用语料；结论=「自训装置可行+验收门可达」，非「主模型可用字典」。
- C 段（qwen3-14b/4b 正式字典）需语料采集另案，本相位不做。
- gemma-scope 与现役 gemma-3-4b 不匹配维持放弃（P4318 定案）。

## 装置规格

- 模型：models/hf/qwen3-1.7b（28 层，hidden 2048，bf16）
- 采集点：layer index 26（倒数第 2 层，等效主模型 L_write=39/40 比例）residual stream 输出
- SAE：TopK，width **8192**，k=32，decoder 列范数归一，encoder 偏置+decoder 无偏置+中心化均值
- 优化：Adam lr 3e-4，bf16 autocast，batch 2048 token 观测，~8k 步（≈16M 观测，语料重复采样）
- 语料：data/lang_bench/*.jsonl 文本字段+data/iso_corpus.jsonl text+data/logic_core/logic_corpus_v1.txt+HF mmlu 缓存（若可读），拼接→qwen3 tokenizer 截 1024
- 数据分块：语料 90% 训练/10% 评估（按行切分，seed 4408）

## 门（验收）

| 门 | 定义 | 判据 |
|---|---|---|
| G-RECON | 评估集重构方差（explained variance：1−‖x−x̂‖²/‖x−μ‖²，评估集 2048 行） | ≥ **0.85** |
| G-L0 | 平均激活特征数 | TopK 构造固定 = 32（±0.5 步内波动仅记录） |
| G-DEAD | 评估集零激活特征占比 | < **10%** |
| G-READOUT | 特征可读出抽检：随机 8 个高频特征，top-8 激活 token 列表产出 | 登记性（产出即过，质量人工评） |

## 判决表

- G-RECON+G-DEAD 过 → **SAE_D_PIPELINE_VALID**（管线验证成功，C 段可提案）
- G-RECON 败（<0.85）→ SAE_D_RECON_FAIL（调参/规格登记，管线修复另相）
- G-DEAD 败 → SAE_D_DEADFEATURE_FAIL

## 锚

- A1 模型 config：28 层/hidden 2048/vocab 151936（加载断言）
- A2 采集点张量形状 (B, 2048) 且 layer index 26 输出非零方差
- A3 训练步数与观测数记录（≥7000 步完成）
- A4 语料 token 总量记录（≥3M token 去重前）

## 方法学守卫

- 不用 SAELens（P3998 环境阻塞教训）——自写 TopK 装置，数学在 selftest 验证
- 训练/评估语料切分隔离（防重构方差泄漏虚高）
- 先落盘纪律：采集缓冲即时训练不落盘 activation（省磁盘），每 1000 步 checkpoint SAE 权重+指标
- GPU 内存预算：模型 bf16 ~3.4GB+SAE 8192×2048×2×2 ≈ 67MB+batch 激活 ≤16GB 上限

## v1.1 勘误（2026-12-17 01:13，训练运行中、判决前登记）

- **G-READOUT 产出口径澄清**：脚本 top-8 激活行回映记录的是「行索引+激活值+残差向量 argmax 维度索引」，
  **argmax 维度索引不是 token id**（残差向量维度≠词表空间）——本相位 readout=登记性锚（产出即过），
  特征→token 的正确解码（最大激活 token 序列回溯）推迟到 C 段正式字典装置；报告中该字段按
  「维度索引占位」解读，不得当 token 解释。
- **checkpoint 频率勘误**：实现为 step 2999/5999 两点+final（非「每 1000 步」）；训练日志每 500 步。
  属实现-冻结文本偏差登记，不影响门与判决（checkpoint 仅作中断恢复用）。
- 训练吞吐实测备注：batch=8 文本×512 token 前向，8000 步预计 1-2h（非冻结时预估 ~1h 上沿）。

## v1.2 勘误（2026-12-17 01:55，判决后登记）

- **G-RECON 评估行数勘误**：冻结文本写「评估集 2048 行」，实现 EVAL_ROWS=**4096** 行——
  更大评估集、口径方向有利（方差估计更稳），门定义与判决不变。
- **sha 对应声明**：report.json 嵌入 `prereg_sha=3633fe93…`=v1 冻结原文（main 启动时读取）；
  v1.1/v1.2 为判决前/后追加勘误（当前文件 sha `adbf8251…`），勘误均为口径登记非门变更。
- **最终结果**：判决 **SAE_D_PIPELINE_VALID**（recon_var=0.8810≥0.85 / dead=0.0569<0.10 /
  L0=32.0 构造固定 / 8000 步 16.39M 观测 / 语料 110082 文本 12.5MB chars）。
