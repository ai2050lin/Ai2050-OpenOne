### P4306 — Gemma 全槽析因：MIXED 分支，AX2 升 [C,C,P] [GPU 21min]

**装置**（PREREG v1 冻结 sha=b86d23c1…，tests/glm5/p4306_PREREG_v1.md）：
P4305/P4284 口径移植 gemma-3-4b-it（34 层，sandwich norm 前向采用
p4077_gemmascale 已验证形式）；层带冻结 early 0-13/mid 14-23/late 24-33；
A5/G-AXIS 记 NA（gemma 无 P4246 谱系 bundle，不构造替代映射防选后）；
锚弱化声明（G-A0 bit 级 + 材料 roundtrip + 维度断言）。

**判决 GEMELEM_MIXED_GEARS0_AXIS_NA**（GPU 捕获 13s + CPU 置换 20min；
states_gemma.npz 先落盘零损失风险）：

| 量 | glm 9b | qwen 14b | gemma 4b |
|---|---|---|---|
| 主效应合计 | .689 | .708 | **.413** |
| 交互合计 | ~.21 | .235 | .235 |
| 残差 | .104 | .096 | **.352** |
| k 槽主效应 | .491 | .538 | **.234**（仍为最大槽） |
| 齿轮 | 0 | 0 | 0（ADDITIVE_FIELD） |
| G-QE | PASS | PASS | PASS |

**理论意义**：
1. **AX2 gemma 格不升格**：加性结构存在（GEARS0+G-QE 与另两模型一致）
   但主效应不主导（MIXED，残差 35%）——AX2 向量最终 [C,C,P]
   （P4301 原始 [C,O,O]→P4305 qwen C→P4306 gemma P）。
2. **规模梯度假说首次量化**：主效应占比 9b≈14b≈0.7 vs 4b=0.41、残差
   0.10 vs 0.35——槽位编码清晰度随模型规模增长；「主效应主导」不是
   架构级普适而是规模/训练量充分条件下的组织形态。工作假设「模型实现
   可能存在粗糙性和特异性」实例化。
3. **定性同构保留**：k 槽仍是最大主效应槽（三模型一致）、ek/qk 仍是
   最大交互对（gemma qe 反超 ek——小模型差异登记）、无齿轮、qe>qk
   可证伪预测三模型三中三。
4. 残差 0.352 = 高阶/非线性成分在 4b 上大量存在——与 P4303「qwen
   写入谱平坦」对照，gemma 4b 连槽位级都不干净；实现形态分化谱完整
   序列：gemma 4b（MIXED/高残差）< glm 9b ≈ qwen 14b（DOMINANT）。

**局限与硬伤**（严格审视）：
- 单点规模（4b vs 9b/14b），无中间规模——「规模梯度」是 2 点趋势，
  不能排除模型族差异（gemma3 vs glm4/qwen3 架构与数据均不同）；
  训练数据/中文能力的混杂未分离。
- gemma 状态范数巨大（ledger total 1.18e12 vs glm 2.7e9，~400×，
  embed_scale 特性 P4077 已知）——相对占比不受绝对范数影响，但
  f32 捕获下 4b 的相对残差可能受精度影响（bf16 大范数量化噪声）；
  残差 0.352 中仪器噪声占比未单独测（登记为待办）。
- AXIS_NA：gemma 谱系轴对齐完全未检验。
- 排除率高于另两模型（e 槽 2560，SentencePiece 分词差异），有效对
  n_pairs 保底过（q 416/e 2432/c 1092/k 520）。

**下一步**：类词槽主效应方向 vs unembedding 类词行 cos（旧账④，
glm+qwen 同跑，检验 k 槽 0.5 主效应的读出端身份）；理论 v3.33
（AX2 [C,C,P] + 规模梯度 + 实现形态分化谱三分）；gemma 谱系材料
采集（P4246 gemma 版，补 AXIS 格）为 proposed（>3h GPU 采集）。

**脚本/产物**：tests/glm5/p4306_gelem_factorial.py；
tests/glm5/result/p4306_gelem_factorial/{report_main.json, states_gemma.npz,
vectors.npz, inter_band.npz, main_console.log}。
