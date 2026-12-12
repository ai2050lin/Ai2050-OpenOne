# P3964 (S5/D4) 预注册：Qwen 剂量异质性分解 + GLM 末期放大归因 + 新模型入门协议 v1 [2026-12-11 14:58]

## 背景与问题
- 3962：Qwen3-14B KO 家族 loss 上升且剂量非单调（KO1 +0.04 → KO4 +0.196 → KO16 +0.099），与 GLM COMPENSATED-SINK（KO 有益，KO4 最佳 −0.1485）方向相反。
- 未决问题 A：Qwen 的有害效应由哪些单元承载？家族内是否存在个别「补偿性」单元（d<0），即补偿是整体缺位还是单元级缺位？
- 未决问题 B：3963 位移曲线反向不对称（GLM 末期放大 0.79→1.82，Qwen 收敛 0.97→0.64）的机制来源——放大由 attention 还是 MLP 贡献？两模型形态差异落在哪个模块？
- 未决问题 C：D2/D3 形成的跨模入门裁决集需固化为可复用协议文档。

## 冻结输入
- Qwen3-14B：Lstar=6、top16/rand16 取自 3962 report.json（P1）。ISO0 能量序由本 phase 以同协议 scan 重算，断言 order[:16] 与冻结 top16 逐位一致，不一致即中止（不进入 loss 臂）。
- GLM4-9B：L4、top16 由 3955 冻结协议 energy_order(mat['iso'], 8833) 现场重算（断言 eo[0]==8833）；rand16 同 3963 协议（SEED=39631，从 eo[64:] 抽 16）。
- NEUTRAL 32 句逐字固定（p3954）；KO 实现恒为 HH 置零（与 3955/3962/3963 同协议）；loss 用 p3962.loss_forward（3963 证其 Qwen 侧自洽，GLM 侧不用于锚比较）。

## R1：Qwen 剂量×单单元分解（NEUTRAL 32 句，teacher-forced CE/token）
臂：NAT；剂量 KO1(top1)/KO2/KO4/KO8/KO16/KO32（能量序）；R17_32（序 17-32 联合）；单单元 KOr1..r16（top16 逐个）；KO16RAND。每臂记录 loss 与 per_row。

### 门
- **G-D4a（非单调复现）**：d(KO4) > d(KO16)。
- **G-D4f（同协议锚复现）**：|d(KO16) − 0.099| < 0.03（3962 同协议值）。
- **G-D4b（单元级补偿存在性）**：≥3/16 单单元 d<0 ⇒ PASS（家族内存在补偿性单元）；全 ≥0 ⇒ FAIL（补偿整体缺位）。两向结果均入账。
- **G-D4c（超加性与 GLM 同向）**：S4 = d(KO4) − Σ_{r=1..4} d(KOr) > 0。
- **G-D4d（随机对照干净）**：|d(KO16RAND)| < 0.02。

## R2：残差流增量归因（GLM 与 Qwen 同协议）
对每模型在 NEUTRAL 上跑 NAT 与 KO16 两臂，逐层捕获 pos0 列三个状态：pre-attn 残差 xb、post-attn 残差 pp、post-MLP 输出 out。残差流线性 ⇒ Δstate(l) = Σ_{b≤l} [Δattn(b) + Δmlp(b)]，其中
- Δattn(b) = || mean_KO(pp−xb)(b) − mean_NAT(pp−xb)(b) ||（向量范数）
- Δmlp(b) = || mean_KO(out−pp)(b) − mean_NAT(out−pp)(b) ||

报告两模型逐层 Δattn/Δmlp 表与 D(out) 曲线。

### 门
- **G-D4e（GLM 末期放大单模块占优）**：GLM 层 30-39 窗内 ΣΔattn 与 ΣΔmlp 中较大者占总体 ≥70%（max ≥ 0.7×(A+M)）。两模块均分 ⇒ FAIL（放大为弥散型），结果照实登记。

## Part3（无 GPU）：新模型入门协议文档
将 D2 裁决集（pos0 谱扫描/P2 KO 方向/P3 生成改写）+ D3 位移曲线 + NF4 精度三件套固化为 `research/glm5/docs/NEW_MODEL_ENTRY_PROTOCOL.md`，含左填充陷阱与 ratio 分母地板两条已知坑。

## 资源与纪律
- 单模串行：Qwen bf16 → GLM4-9B，一次只载一个模型；预计 ≤60 min（<3h，直接运行）。
- 左填充判据恒为 (pos==0)&vb；不使用裸 pos==0。
- smoke=NEUTRAL[:6]+单单元仅 r1..r4+剂量 KO1/KO4/KO16；main 前 freeze sha256。
