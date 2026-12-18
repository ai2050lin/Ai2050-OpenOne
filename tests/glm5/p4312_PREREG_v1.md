# P4312 PREREG v1 — 盲预测③：构型 patch vs 神经值替换双证移植（qwen/gemma）

冻结时间：2026-12-16 12:56（CST）。模型：Qwen3-14B → gemma-3-4b-it（串行）。

## 1. 冻结预言（P4301/M1 AX1 盲预测③）

AX1 相对编码的 glm 格=C（P3942：构型子空间干预满翻转 vs top-256 神经元值替换
0/990）。移植 qwen/gemma 预言：**构型 patch 满翻转 vs 值替换无效**。

## 2. 材料（全部冻结在盘，零新采集）

- rows：P4305/P4306 的 832 句全组合（4 量词×13 实体×4 系词×{一种,水果,动物,家电}）。
- receiver=(q,e,cp,'水果') 类句；donor=(q,e,cp,'动物'/'家电') 错误归属句——同
  q/e/cp 仅类词不同，句式对齐。
- 类对三组：水果→动物、水果→家电、动物→家电；实体限真属 source 类者。
- 构型子空间 S=span{mains_k[L,wi]}（3 类词主效应方向，读出层，Gram-Schmidt 正
  交化，≤3 维）。来源：p4305/p4306 vectors.npz（冻结）。
- 类词读出 token：每类词首 token id（per-model tokenizer 编码）。

## 3. 干预（末位状态，readout=LAST 层 block 后；辅读 L-2 后）

- 臂 CONF：h_rec ← h_rec + P_S(h_don − h_rec)（P_S=到 S 的正交投影）。
- 臂 VAL：坐标=d(h_don−h_rec) 在 S 正交补上的 top-256 绝对值坐标，这些坐标值
  替换为 donor 值（不动 cls 构型）。
- 臂 VALR：随机 256 正交补坐标替换 donor 值（置换对照）。
- 登记项 VALFULL：不排除 S 的 top-256（诊断）。

## 4. 门与判决

- G-CONF：CONF 臂类词 argmax 翻转率（rece 类词→donor 类词）≥0.70。
- G-VAL：VAL 翻转率 ≤0.15；G-VALR 同门。
- 模型级判决：DUALCONF（CONF≥0.70 且 VAL≤0.15）/ CONF_ONLY / VAL_ACTIVE / BOTH_FAIL。
- 合取判决（两模型）：BLIND3_PASS（两模型 DUALCONF）/ BLIND3_PARTIAL（恰一模型
  DUALCONF 或出现 CONF_ONLY）/ BLIND3_FAIL。
- 辅读层结果只登记不设门。

## 5. 锚与纪律

- states/vectors 冻结 sha 记录；臂计算纯离线（读出层状态单次采集后 CPU 构造
  三臂 patch 状态，再各一次前向读 logits）。
- 先落盘：raw（每臂每句对 margin）在任何门判定前写 npz。
- 已知局限（预登记）：donor 句含类词词面 token（构型含词面成分，AX1 命题本身
  允许）；实体每类 ~4 个（功效有限）；gemma tied embedding 读出用 embed_tokens 行。

## 6. 脚本

tests/glm5/p4312_configpatch_dual.py --model {qwen,gemma}；两 stage 串行执行。
