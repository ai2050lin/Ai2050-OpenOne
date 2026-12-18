# P4336 PREREG v1 — S6 退化帧端点复核（2026-12-16 20:30 冻结）

## 1. 问题

P4331 中 qwen S6 帧（`{e}算{c}这种`）唯一退化：n_valid=100/156（其余帧 142-154）、
flip_self=0.55（其余帧 0.92-0.98，自体臂=该帧 delta 自身 top3，构造上最优）。
**问题：该退化=读出位被后缀续写先验污染（材料/口径缺陷，S6 反例降权），
还是「这种」真实改变类信息读出（写通路语义效应，律 2 边界反例升级）？**

## 2. 已有零 GPU 证据（探索性，登记不作门）

1. S6 无效行（56）argmax 分布：动物 46 / 水果 10；ks=家电占 32——
   「动物」在「这种」后成为系统性优选类词首 token（疑似「这种动物」高频
   续写先验）。
2. 无效行 top1−ks 差距 med=1.09（q25 0.78 / max 3.69）——弱偏好非平谱噪声；
   S6 帧类词 logit spread med=1.78（其余帧 3.86-4.25）=端点整体弱化。
3. 因果论证：类词收尾位置状态不受后续 token 影响（causal），S6 delta=「这种」
   处理本身；S0 前缀（P4319 F1 冻结）own-rate=0.833（家电 1.000/动物 0.846/
   水果 0.654）=类词位写入端信息在场的分类学差异。
4. S6 连自体臂也只 0.55（其余帧 0.92-0.98）→ 端点级退化，非 src 通路特异
   ——P4331 S6=0.1000 的反例证据力由此降权的论证成立与否取决于本相门。

## 3. GPU main（冻结 states 零重采，仅 lm_head 读出）

数据：p4331 states_qwen.npz / states_gemma.npz 的 Hr_S6、Hr_S3（末位态，
冻结）；P4331 raw npz 提供 valid 掩码与 mg_base。引擎 m.logits=final norm+
lm_head 全词表。

计算（双模型，qwen 为主门对象、gemma 对照登记）：
- S6 与 S3（对照帧）各 156 行全词表 logits；
- 每行 top-10 token（id+surface 解码）；
- 3 类词首 token（P14.CLS_TOKEN1）的 full-vocab rank 与 logit；
- M1 = S6 无效行中 full-vocab top1 ∈ 类词首 token 集的比例（qwen n=56）；
- M2 = S3 无效行（n=14，稳定性注记）与 S3 全行的同比例（对照登记）；
- M3 = S6 全行「动物」首 token full-vocab rank 中位数；
- M4 = S6 全行 3 类词首 token rank 中位数（对照 S3 同指标）。

## 4. 门与判决（预注册）

- **G-CONT：M1 ≥ 0.5**
- **G-RANK：M3 ≤ 10**
- 判决：
  - G-CONT ∧ G-RANK → **READOUT_CONTAMINATED_ENDPOINT**（S6=读出污染帧：
    类词首 token 是该位置的真实高频续写候选，端点非类词判决点，所有臂共享
    退化；律 2 qwen 阈值面维持，P4331 S6 边界反例降权为「读出污染帧反例」；
    后缀语义类型梯度的 qwen 面需在排除污染帧后重述）
  - M1 < 0.5 且 M3 > 10 → **REAL_STATE_CHANGE_CANDIDATE**（「这种」真实
    改变类信息读出，升格为律 2 语义效应反例候选；需下相补线性探针定位）
  - 其余 → **PARTIAL**（登记细分）。

## 5. 复用与查重

- states/raw 全部零重采自 P4331 冻结产物；无同型 full-vocab 端点污染检验
  在册（本轮 MEMO 检索）。GPU 预算 <10 min（lm_head 矩阵乘+解码），3h 门内。
- 多字后缀 token 审计缺陷（P4331 登记）：本相顺带补全 S6/S7 的 tokenizer
  分段审计（注册项非门）。

## 6. 风险与硬伤预登记

- M2 的 S3 无效行仅 14 行，比例指标不稳——降为登记项。
- 「动物」续写先验若同时存在于 gemma S6 但 gemma 端点不退化（self=1.0），
  说明污染=先验×端点弱度联合；gemma 行仅登记不判。
- top1 ∈ 类词首 token 的判定用首 token id 精确匹配；类词多 token 后续
  token 不在判定集（登记局限）。
