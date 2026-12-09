# COLOUR_C15_GLM9_CHAIN_PREREG_v1（E4b-1：C15 指针链跨族移植 GLM-4-9B）

## 1. 背景与动机
C15 在 Qwen3-4B 判 CHAIN-RESOLVED（E2，指针链 100% 链式组合，纯推理时 KV 操作）。E4a 已证 KV 读取介导跨族成立（GLM blockALL flip=0.000）。本实验把"解引用-再绑定"检验移植到 GLM-4-9B，检验指针链的运行时结构是否也为跨模型不变量。

## 2. 设计（与 4B C15 逐字同源，三处跨族适配）
- 模型/引擎：GLM-4-9B BF16 层流引擎 kv_bf_glm9（40 层，R-MET-52 已过）；4B 为 36 层。
- 材料生成器：伪词对在 GLM 分词器下重导（排除色词子串、roundtrip、≤3 token；前置探测产出率 12%，预算充足）。
- 颜色读出方向：glm_choices 从 GLM 词表重导 11 色 token id 集（E4a 已验证模式），mean 输入嵌入行单位化。
- 其余不变：8 臂（base/direct/chain/chain-rev/chain-distract/chain-blockT/blockR/blockRnd）× 64 伪词对 × 2 帧=1024 行；span 级全深度阻断（L0–39）；双位置投影（ask-B 名词位 + 末位）40 层全曲线；WIDTH=192（最长臂 82 token，预检实测）。

## 3. 判决（与 4B C15 判据逐字同源）
- CHAIN-RESOLVED（E2，E+1）：chain≥0.50 且 (share_T>0.10 或 share_R>0.10)；子标签 REL-MEDIATED/TEACH-DOMINANT。
- CHAIN-DISTRIBUTED（D16）；CHAIN-NULL（E 负结果）；NULL-CONTROL-ABSENT（direct<0.60）；LEAK-DETECTED（base>0.30）；TECH-FAIL。
- 跨模型对照锚（报告非门）：4B 的 chain=0.984/share_T=0.436（C15 归档）。

## 4. 技术门
roundtrip 1024/1024；每臂首包 repeat 前向逐位相等；chain vs base logits 差>0；block 臂 vs chain 全深度投影差>0（阻断真实发生，rnd 臂同）；双投影形状断言。R-MTH-37/41 照旧。

## 5. 功效
64 对 × 2 帧（n=128/臂）；floor 0.091 vs chain 0.50 power>0.999；share MDE≈0.10（D19/D23）。GLM 层流估单段 ≤20 min，CAP=2400s。

## 6. 边界与止损
只检验伪词颜色域、GLM-4-9B 单快照；不推广真实物体先验域。CHAIN-NULL 时止损：不重开同设计，登记跨模型分化后转入 C16 移植。判决后不调阈值。
