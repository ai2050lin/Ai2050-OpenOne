# COLOUR_C16_GLM9_LANGKEY_PREREG_v1（E4b-2：C16 跨语言重键跨族移植 GLM-4-9B）

## 1. 背景与动机
C16 在 Qwen3-4B 判 TRANSFER-CONFIRMED（E2，重键不重存，键=KV 寻址别名）。本实验在 GLM-4-9B 复测同一属性级检验：同一属性值是否跨语言 surface 键可检索且因果依赖键本身。

## 2. 设计（与 4B C16 逐字同源，三处跨族适配）
- 模型/引擎：GLM-4-9B BF16 层流引擎 kv_bf_glm9（40 层）。
- 伪词与中文色词均在 GLM 分词器下重导（前置探测：11 英文色词单 token 全可导；11 中文色词各 3 token 正常编码；混排布局如实登记）。
- 计分池=11 英文色词 GLM token id 集（glm_choices 模式），计分引擎零改动。
- 其余不变：6 臂（base/direct-en/direct-zh/zh-conflict/direct-zh-block/direct-zh-sham）× 64 伪词 × 2 帧=768 行；span 级全深度阻断；WIDTH=192。

## 3. 判决（与 4B C16 判据逐字同源）
- TRANSFER-CONFIRMED（E2，E+1）：direct-zh≥max(0.30, 0.5×direct-en) 且 block 下降≥0.20 且 sham 不阻断（|win(sham)-win(direct-zh)|≤0.10）。
- TRANSFER-PARTIAL / TRANSFER-BLOCK-INCONCLUSIVE / TRANSFER-WEAK（D16）；TRANSFER-FAIL（D16+E 负结果）；NULL-DIRECT-EN-ABSENT（direct-en<0.60）；LEAK-DETECTED；TECH-FAIL。
- 跨模型对照锚（报告非门）：4B 的 direct-en=0.953/direct-zh=0.703/block 下降 0.664（C16 归档）。

## 4. 技术门
roundtrip 768/768；repeat 逐位相等；direct-zh vs base logits 差>0；block/sham vs direct-zh 全深度投影差>0；布局同一性（direct-zh/-block/-sham 三臂 input_ids 逐位同源，R-MTH-41 扩展）。R-MTH-37 照旧。

## 5. 功效
64 对 × 2 帧（n=128/臂）；floor 0.091 vs zh 0.30 power>0.99；block-drop MDE≈0.10（D19/D23）。CAP=1800s。

## 6. 边界与止损
只检验伪词颜色域、混排布局、GLM-4-9B 单快照；不推广纯中文句式。TRANSFER-FAIL 时登记跨模型分化（属性级重存成立）并修订阶段四路线。判决后不调阈值。
