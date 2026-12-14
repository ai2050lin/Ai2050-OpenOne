# METHODS_READOUT v1 — 行为预测读出口径制度（P4180=R 线 R5b，零 GPU 一次落盘）

> 日期 2026-12-14。来源：P4079（LL_READABLE_FOUND，final RMSNorm→lm_head 真实读出路径重检）+ P4052（norm 转换改变相关性的首次发现）+ P4170 R5b（「final RMSNorm 口径规则制度化到一切行为预测」）。本文件是该规则的制度化文本：**所有行为预测类测量（logit-lens、方向读出密度、margin 预测、读出归因）必须遵守本口径**。

## 1. 规则（单一读出路径）

glm4-9b 的行为读出唯一合法路径：

```
logits = (final_rmsnorm(h) ) @ W_U^T
final_rmsnorm(h) = h / sqrt(mean(h^2) + eps) * gamma
```

- **gamma**：`model.norm.weight`，自 `models/hf/glm4-9b-chat-hf/model-00004-of-00004.safetensors`（P4079.load_norm_w 同款加载）。
- **eps**：config.json `rms_norm_eps` = 1.5625e-07。
- **W_U**：lm_head 权重 (151552, 4096)，行=vocab（P4070.load_lmhead 同款）。
- 参考实现：`tests/glm5/p4079_llens.py::rmsnorm`（数值 trap 已测：rms=sqrt(mean(h²))，非 sqrt(sum)）。

## 2. 禁止事项

1. **禁止 raw-state 投影作行为预测**：直接 `h @ W_U^T`（跳过 final RMSNorm）的相关系数会系统性偏移（P4075 raw 口径 z_isa −0.37 vs P4079 真口径 L34 z_isa +2.10——符号都可以翻转）。raw 口径只允许作诊断对照，且必须双口径并报。
2. **禁止中间层 logit-lens 冒充末层**：中间层 lens 必须显式声明层号，且不得与末层行为预测混同（P4079 band 数据：L20-26 lens 读数与 L34 质异）。
3. **方向/子空间读出密度同样适用**：任何「方向×unembedding 行」的密度、余弦、投影贡献，方向向量须先过 final RMSNorm（P4176 R2b 口径）——gamma 逐通道缩放非方向保持，跳过它会引入系统性偏置。

## 3. 适用范围与双口径例外

- 适用：行为 margin 预测、读出密度谱（R2b）、logit-lens、组件归因到 vocab 的映射、锁箱正向预测（R4b）。
- 例外（双口径并报）：纯几何量（质心、轴、能量占比、子空间主角度）不经过读出路径，维持原口径；但**一旦把几何量映射到 vocab/logit 空间即触发本规则**。
- P6o bare（mean token embedding）词行近似不受影响——它定义在 unembedding 行空间内部，与读出路径正交；但用词行给方向打分时须按 §1.3 处理方向。

## 4. 失败案例存档（为什么有这条规则）

- P4070/P4075（raw 投影）：实体词法迹 NOT FOUND → P4079 真口径后 L34 z_isa 2.10 FOUND——假阴性。
- P4032/4033 衰减-重编码曲线（state 域）与行为 logit 域的映射必须经过 §1 路径（R4a→R4b 链）。
- P4176 首跑在密度谱采用真口径，与随机方向对照同口径——对照分布必须与被测对象同口径，否则百分位失义。

## 5. 维护

- 规则变更须新版本号（v2+）并在 MEMO 登记相位号；理论文档（THEORY_COMPOSITION v3.10 方法学节 / 论文 v3）引用本文件。
- 实现单一来源：`p4079_llens.load_norm_w/rmsnorm` + `p4070_entitycirc.load_lmhead`；禁止各脚本内联重写（P4176 已按此复用）。
