# P4409 PREREG v1 — SAE C 段：qwen3 正式字典训练（C1=4b bf16 / C2=14B nf4 快照）

冻结时间：2026-12-17 02:12 ｜ GPU：长任务（用户已授权 >3h：本轮指令=「SAE C 段（正式字典）——qwen3-14b/4b 正式字典训练 + gemma 谱系采集」） ｜ 目标相位：P4409 ｜ 依据：P4318 D→C 链之 C 段 + P4408 D 段验收通过（SAE_D_PIPELINE_VALID）

## 定位声明（诚实边界）

- **显存硬约束改规格（v1 关键决策）**：本机 GPU 总显存 16303 MiB（非 84GB 卡）。Qwen3-14B bf16 权重 ~28GB 不可装载；历史先例（P1118）disk offload 仅 smoke 级、对 16M+ 观测训练不可行。故 C 段定两段式：
  - **C1 = qwen3-4b，bf16 完整精度**（权重 ~8GB，无量化妥协）——主交付
  - **C2 = Qwen3-14B，nf4 量化快照**（bnb 0.49.2，4bit 权重 ~7.5GB，compute dtype bf16）——**字典归属=该 nf4 量化快照**，非 bf16 主线快照；后续机制实验若用此字典须同快照（同量化配置加载），或另案 bf16 采集。诚实登记，不混称。
- 语料：**wikitext-103-raw-v1 train**（两 parquet 分片，1801350 行 / 538M chars ≈ 135M token，HF 官方分发 2026-12-17 下载，通用百科域）——正式字典语料，窄域语料不入（防分布混杂）。
- P4408 D 段装置直接复用（TopK 8192→16384、k=32→64、mu 中心化、decoder 列范数归一、流式采集直喂训练）；**readout 补全**：本相位 buffer 携带 token id，特征→token 真实解码（P4408 v1.1 勘误遗留项闭合）。

## 装置规格

| 项 | C1 (qwen3-4b) | C2 (Qwen3-14B nf4) |
|---|---|---|
| 层数/hidden | 36 / 2560 | 40 / 5120 |
| 采集点 | layer 34（倒数第 2 层）residual | layer 38（倒数第 2 层）residual |
| SAE width / k | 16384 / 64 | 16384 / 64 |
| 加载 | bf16 CUDA | BitsAndBytesConfig nf4 + bnb_4bit_compute_dtype=bf16 |
| 步数 / 观测 | 16000 步 ≈ 32M obs | 12000 步 ≈ 24M obs |
| batch | 8 文本 × SEQ 512 | 8 文本 × SEQ 512（显存保守） |
| 优化 | Adam lr 3e-4，bf16 autocast | 同左 |
| 评估集 | wiki103 行级 90/10 分离，8192 行 | 同左（同 seed 派生） |

- 语料行预处理：按 '\n' 段切分→去空段→长度 ≥64 chars 保留→qwen3 tokenizer 截 512
- 训练/评估文本行级 90/10 分离（seed 4409），防重构方差泄漏
- checkpoint：每 4000 步 + final

## 门（验收）

| 门 | 定义 | C1 判据 | C2 判据 |
|---|---|---|---|
| G-RECON | 评估集 explained variance：1−‖x−x̂‖²/‖x−μ‖² | ≥ **0.85** | ≥ **0.75**（门放宽理由：nf4 量化噪声入 residual+5120 维高熵；差异在 MEMO 报告中显式说明） |
| G-L0 | 平均激活特征数 | 构造固定 = 64 | 同左 |
| G-DEAD | 评估集零激活特征占比 | < **10%** | 同左 |
| G-READOUT | 高频 8 特征 top-8 激活 token **真实解码**（token id→字符串）产出 | 登记性+可读性人工评 | 同左 |

## 判决表

- C1: G-RECON+G-DEAD 过 → **SAE_C1_4B_VALID**；G-RECON 败 → SAE_C1_RECON_FAIL；G-DEAD 败 → SAE_C1_DEAD_FAIL
- C2: 同构 → **SAE_C2_14B_NF4_VALID** / SAE_C2_RECON_FAIL / SAE_C2_DEAD_FAIL
- C1 过+ nf4 前提下 C2 RECON 败 → 登记「量化快照字典不可行」结论，C 段部分交付（C2 需 bf16 换卡另案 proposed）

## 锚

- A1 两模型 config 断言（4b: 36 层/2560；14B: 40 层/5120；vocab 151936）
- A2 采集点首 batch 形状与方差非零（两段各自记录）
- A3 步数与观测数记录（C1 ≥15000 步完成；C2 ≥11000 步完成）
- A4 语料量记录（wiki103 ≥130M chars 训练侧）
- A5 readout token 解码产出非空（每特征 ≥8 token 字符串）

## 方法学守卫

- 装置= P4408 已验证代码路径移植（selftest 数学 trap 同款：TopK 掩码/死特征计数/列归一恒等/重构恒等）
- 训练/评估分离同 P4408；mu 取训练首 batch
- 量化快照声明写入 report（C2 quantization_config 全量记录）
- GPU 内存预算：C1 ≈ 8GB 权重+1GB SAE+激活 <12GB；C2 ≈ 7.5GB 权重+2GB SAE(含 adam)+激活 <11GB——两者均 <16GB 上限，串行执行（AGENTS 第 13 条一次一模型）
- 进度日志：每 500 步一行（步/loss/L0/tok/显存），flush=True
- 磁盘：D 盘余 140G，语料 0.3GB+SAE 权重 ~1GB，预算内
