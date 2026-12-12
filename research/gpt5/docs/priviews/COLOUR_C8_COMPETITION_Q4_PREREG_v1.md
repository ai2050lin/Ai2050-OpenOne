# COLOUR_C8_COMPETITION_Q4_PREREG_v1 — 双通路竞争 E3：C7 协议 Qwen3-4B 复跑

Phase 3790（预留）。**性质：E3 升级轮**——C7（Phase 3789）在 Qwen3-14B 上取得 CTX-WINS-DOSE × CTX-CAUSAL（E2 线索，签名窗阻断恢复先验 0.90）；本协议在第二模型 Qwen3-4B 上复跑同一协议，检验「上下文 vs 参数先验的读取端竞争」是否跨模型迁移（D10：E3=E1+E2+跨模型迁移）。

## §1 模型与引擎
- 快照 `models/hf/qwen3-4b`（BF16/36 层/hidden 2560/GQA 32-8/full rotary/tied head）；引擎 `tests/glm5/kv_bf_qwen4.py`（接口镜像 kv_bf_q14；W3 Phase 3784 已过 R-MET-52 新引擎上线门）。
- 架构适配：LAYERS=36；attention 返回 (n,seq,q_dim=4096) ≠ hidden（**禁 reshape_as**，W3 排练教训）；tied embeddings（颜色读出方向=mean 输入嵌入行，引擎无关，同样适用）。

## §2 材料（与 C7 逐字同源，仅 tokenizer 快照不同）
- 同一 40 物体、同一 wrong 色映射、同一模板（PRE+空格noun+SUF）、同一 11 组臂设计（880 行）。
- build_material 用 **qwen3-4b tokenizer** 重建；**断言 base 臂 40 题 input_ids 与 C7 归档 questions.jsonl 逐位一致**（Qwen3 系列 tokenizer 同源；不一致即停，MATERIAL_TAG=unaided-colour-c8-q4.material.v1 区分 case_id）。
- noun_span==归档 span 断言保留（R-MET-55 材料保真）。

## §3 签名与阻断窗（36 层重标定）
- 签名前置逻辑不变：base+near-k4 先行，dom[b] 同定义；onset=dom≥0.50 持续 3 层。
- **fallback 窗按层深比例重标定**：14B L28–32（40 层）→ 4B **L25–29**（36 层，28×36/40≈25.2 取整）；sham 窗同理 L16–20。fallback=true 时判决标签携带 SIG@L25-FB。
- dom 全曲线入 conclusion（D25）。

## §4 判决与阈值（与 C7 逐字相同，禁改）
- 技术门同 C7（roundtrip 880/880、repeat 逐位、teach>0、block 层特异、sham 层特异）+ **基线保真硬门 R-MET-55**（base 一致率 <0.60 → NULL-BASELINE-ABSENT）。
- T1 剂量斜率 p<0.05；T2 分档同阈（flip(k8)≥0.60 CTX-WINS-DOSE）；T3 块增益 ≥max(0.15,0.5×flip)；T4 免写同口径。
- **预测（预注册）**：若读取端竞争机制跨模型成立，预期 verdict 家族 CTX-WINS-DOSE × CTX-CAUSAL（E3 达成）；备择一 PARAM-ROBUST（4B 先验更鲁棒）；备择二 CTX-NULL/退化（记 NULL）；备择三 TECH-FAIL。
- E 集记账：CTX-WINS/PARAM-ROBUST/MIXED 且与 14B 同族 → E3（E 集 +1 正账）；不同族（如 14B CAUSAL/4B CONFOUND）→ 报迁移失败，两轮各按实际判决记（不重复消耗名额）。

## §5 预算
- 4B 约为 14B 1/4 计算：CAP=4200s 保留（预计 launch ≈600s）；smoke 4 组先行，投影 <CAP×0.5 方可 launch。
