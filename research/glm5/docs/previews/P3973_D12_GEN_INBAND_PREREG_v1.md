# P3973 (D12) 预注册：带内 gemma 生成端 —— greedy/CRN 转向率与两账脱钩 + THEORY v4

- 取号: memo_phase next @ 2026-12-11 19:45:09 → **Phase 3973**
- 线别: D12（跨模理论收口·生成端）；前作 3960（GLM greedy 81%/CRN 92%）、3962（Qwen3 greedy 59.4% vs RAND 10.9%）、3963（CRN 协议移植）
- 模型: gemma-3-4b-it 本地快照，引擎 `tests/glm5/kv_bf_gemma3.py`（sha 断言 == 3970 冻结 c6d9a194…）
- 材料: NEUTRAL 32 句（smoke 6 句）；prompt = [BOS] + 句（带内协议，同 3972）

## 冻结协议

1. **锚复现（assert 非 gate）**：pos1 扫描（同 3972 协议）Lstar=11 top1 与 9054.0 相对差 < 0.05；top16 取扫描能量序前 16，KO 臂锚 L11/top16。
2. **Greedy 三臂**（MAX_NEW=24）：NAT / KO16 / KO16RAND（seed 39731, inter 内无放回 16 单元）。
   - divergence：首分歧步、div_rows、div_frac（对 NAT 逐行比较生成段）。
   - gen_ce：clean 模型（无 KO）teacher-forced CE，仅生成段 24 位。
3. **CRN 三臂**（T=0.7，共享 Gumbel 噪声流，3960/3963 协议逐位移植）：同三臂同指标。
4. **两账**：转向账 = div_frac(KO16)；质量账 = gen_ce(KO16) − gen_ce(NAT)。脱钩判定 = 转向高且质量不劣化。

## 门（冻结阈值）

- **G-T1 greedy 转向特异**：div_frac(KO16) ≥ 0.3 且 div_frac(KO16) − div_frac(KO16RAND) ≥ 0.15。
- **G-T2 CRN 保持**：CRN 臂同 G-T1 阈值。
- **G-Q1 质量账脱钩**：Δce(KO16) ≤ +0.05（γ<0 预测：转向伴随质量不劣化甚至改善）。
- **G-Q2 RAND 特异（质量账）**：Δce(KO16RAND) ≤ +0.05。

## 预测

- P（主）：KO16 转向率高（≥0.5，参考 GLM/Qwen3 形态）、质量账 Δce ≤ 0（带内清偿形态下生成端无代价）→ 两账脱钩成立。
- Q（备）：KO16 转向率 < 0.3 且质量账显著改善 → 「补偿过度致输出惯性」假说，登记不裁。

## Part 2 THEORY v4（CPU 文档，同 phase 记账）

`research/glm5/docs/THEORY_DECOMPOSITION_v3.md` 追加 v4 章节：
①γ 五点谱（GLM −0.108 / Gemma带内 −0.680 / Qwen2 +0.002 / Qwen3 +0.139 / Gemma-OOD +0.215 不入谱）；②镜像罚-γ 符号相关（γ<0↔镜像最陡、γ≥0↔≈随机；OOD 点不入证）；③调谐门按 γ 符号条件化（有益域 near/far 数值序翻转）；④「巨放电=首内容位属性」修订与入门协议 v1.2（BOS 处理、双扫描登记 pos0/pos1、按最强族定锚）回填 NEW_MODEL_ENTRY_PROTOCOL.md。

## 硬伤预算

- 生成质量基线未知：NEUTRAL 32 句直接续写（非任务型 prompt），greedy 重复风险由 distinct-2 记录；转向率解释限于「内容轨迹改变」，不外推语义质量。
- 单快照单 seed；KO 仅清零式仅 L11；CRN 单温度 0.7。
