# P4306 PREREG v1 — GEMMA 全槽析因（P4305/P4284 口径移植，AX2 gemma 格）

冻结时间: 2026-12-16 12:10 (CST)
父相: P4284（glm）、P4305（qwen，判决 ELEMFACT_DOMINANT_GEARS0_AXIS_
DIVERGENCE，逐槽分数与 glm 一致）、P4301（AX2 现役 [C,C,O]）
装置来源: tests/glm5/p4305_qelem_factorial.py（= P4284 移植版）
Engine: tests/glm5/kv_bf_gemma3.py（gemma-3-4b-it，34 层，width 2048，
sandwich norm：post_attention norm 于 attn 输出、pre/post_feedforward norm
夹 MLP——前向循环采用 p4077_gemmascale.forward_to 已验证形式）

## 1. 目的

AX2 加性组合 gemma 格 OPEN。移植全槽因子分解（832 句同材料）到 gemma，
检验第三模型是否同属主效应主导加性场。若 gemma 亦 DOMINANT+GEARS0，
AX2 升 [C,C,C] 全闭合。

## 2. 材料（与 P4284/P4305 逐字相同）

832 句 '{q}{e}{c}{k}' 全因子网格；gemma tokenizer roundtrip 断言
（SentencePiece 逐字分中文，预注册容忍：若个别词 roundtrip 失败属装置
中止非判决分支）。

## 3. 层带划分（gemma 34 层适配，冻结于结果前）

按 glm/qwen（40 层）的「late=最后 10 层、mid=10 层」比例原则：
early 0-13（14 层）/ mid 14-23（10 层）/ late 24-33（最后 10 层）。

## 4. 分析与门（P4284 冻结口径逐字移植）

- A1 等长配对主效应 + 排除登记；A2 带账本（守恒门 5e-5）；
  A3 残差全格重分配置换零假设 2000×6 对×3 带（seed 4306）+ METHOD
  DEVIATION 说明移植；A4 残差占比。
- G-A0 重复捕获 bit 级 dev=0；G-INTERACT/G-QE 同 P4284。
- **A5/G-AXIS 不适用（NA）**：gemma 无 P4246 谱系 bundle
  （states_glm/qwen.npz 仅两模型），无预注册轴映射对象；AXIS 格如实
  记 NA，不构造替代映射（防选后）。
- **锚弱化声明**：无 angle_D_gemma（P4246 未采 gemma），G-ANCHOR 由
  G-A0 bit 级 + 材料 roundtrip + 维度断言替代；此为移植范围限制，
  登记，非判决门放松。
- 判决: GEMELEM_{struct}_GEARS{N}_AXIS_NA，全分支合法。

## 5. q4305 教训内置

- states 先落盘（states_gemma.npz）再分析；分析段崩溃零 GPU 损失。
- LAYERS 全局改 34，BANDS 断言与层循环同步；anova/perm 数学不变。

## 6. 资源

gemma-3-4b 832 句×34 层（宽度 2048），估计 10-20min GPU + 20-40min CPU
置换段；≤3h 直接跑。结果: tests/glm5/result/p4306_gelem_factorial/。
