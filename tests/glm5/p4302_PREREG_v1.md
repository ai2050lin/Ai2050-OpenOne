# P4302 PREREG v1 — GLMPROP_TRACE glm 传播对照（AX7 盲预测检验）

**冻结时间**：2026-12-16 09:55
**出处**：P4301 AX7 传播保守存在性向量 glm=OPEN；盲预测①已冻结（P4301 §3）：glm 逐层 Q 追踪预期无翻号（Q 单调），amp/步进画像不预设。
**性质**：GPU 相（预计 <30min，≤3h 直接跑）；口径=P4292/P4297 rem/inj 装置逐字移植到 glm + P4155/P4156 质心轴材料。

## 1. 可证伪命题

- **H（AX7 盲预测检验）**：glm 状态空间内干预传播保号（Q 单调无翻号）。
  - 命中（Q39>0）：AX7 glm 格 P4301 OPEN→C，三模型图景闭合（qwen/gemma/glm 全保守）。
  - 证伪（Q39<0）：AX7 glm 格证伪=重大翻案——「传播翻号总在读出级」不成立为跨模型规律，glm 存在传播级翻号；行为分岔定位理论修正。
- **H-AMP（画像，不设门不预设）**：amp 画像（范数放大/步进结构/镜像对称性）记录用于三模型传播动力学对比（P4297 gemma 无放大 vs qwen 1.30 放大）。

## 2. 装置（全沿用冻结管线）

- 模型：kv_bf_glm9.Engine（glm-4-9b-chat-hf bf16，40 层），GPU 串行。
- 材料：M142 v2 帧族材料（M142.MAT 冻结，sha 记录），主臂=TENSE 族（P4156 通道最干净：dose 线性单调无饱和、P4155 mu 单轴恢复 98.6%）；seen 对用于 mu 构建，lock 对用于注入观测（全部 lock 对，量尽量大避免欠定）。
- 方向 u=TENSE 末列质心轴（mu_delta=seen[0::2]−seen[1::2] 末列均值，P4155 口径，f32 供体）。
- 干预：P4292 形式 `h - dose*(h@u)u` 在 LQ=36 入口（40 层对位 qwen L36/40），dose=+1（rem）/-1（inj）对称双臂；对照=rand 正交方向同 dose 双臂。
- 捕获：CAP_LAYERS=[34,35,36,37,38,39] post-block 末列 f32 + entry（L36 注入后瞬时）。
- 行为端：lock 句类词 gap（aid/bid 单 token probes，P4156 probe_ids 口径），Δg=arm−base。

## 3. 门（预冻结；分母臂预检）

- **G-ANCHOR**：①材料 sha256==M142.MAT 记录值；②base capture 重复 run bit 级 dev=0（ga0 式）；③TENSE nat≥0.3（P4156 已过，预检分母臂合法性——G-RAND 分母=主臂 |Δg|）。
- **G-PRE**：LQ 前层（34,35）臂=base 逐位（构造性，max|dev|=0）。
- **G-RAND**：max(|rem_rand Δg|,|inj_rand Δg|) ≤ 0.3×|rem Δg|（TENSE）。
- **G-STATE（主门）**：Q39=Δs39@u/E（E=Δentry@u，row-level 族均值方向场）>0 → NOFLIP；<0 → STATEFLIP。
- **G-AMP（画像）**：amp39=‖Δs39‖/‖Δentry‖ 记录（>1 AMP / ≤1 NOAMP）。
- **判决命名**：`GLMPROP_{NOFLIP|STATEFLIP}_{AMP|NOAMP}_{RANDOK|RANDACT}` / `REPRO_FAIL`（anchor/pre 失败即停止解释）。STATEFLIP 也是合法判决（盲预测可证伪）。

## 4. 陷阱继承

①先落盘纪律：delta npz+raw margins 在 report 组装前落盘；②P4299 实体单元口径：阶梯分解用实体单元（lock 句结构若含 ro 恒等行按实体取首行）；③smoke 覆盖全部门分支；④numpy bool 进 JSON 前 bool()；⑤glm bf16 batch 组成敏感——BATCH 固定并记录，不中途改；⑥类词 gap probes 单 token 断言（P4156 roundtrip）。

## 5. 诚实边界

- 单族（TENSE）主臂：P4156 显示四族质心轴几何互正交、行为通道族特异，TENSE=最干净通道；四族扩展留作后续（如 STATEFLIP 翻案则立即扩四族复核）。
- LQ=36 为换算带对位选择（非扫描）；注入层敏感性不在本相。
- amp 无门不预设：命中/未命中均只作画像登记，不改判决命名结构。
