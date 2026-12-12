# P4004 / E2 预注册 v1：circuit-tracer 归因图——格式/内容两路分离的第三方重现

## 科学问题

circuit-tracer（nnsight backend，Anthropic 开源）的第三方归因图能否复现 P4003 的"格式/内容两路分离"结构？即：is-a QA prompt 末位 logit 的归因图中，内容 token（Yes）与格式 token（\n）的归因子图是否特征级分离？

## 资产与 branch 登记

- **model_switch branch（预注册时即知，如实登记）**：原计划 gemma-3-4b-it + Gemma Scope 2 transcoder，但 TranscoderSet 要求 0..max 连续层覆盖（架构断言），Gemma Scope 2 仅有层 9/17/22/29 transcoder，且无 gemma-3 CLT 公开资源——不可行。降级为 **gemma-2-2b-it**（circuit-tracer 黄金标准生态：jushuai/circuit-tracer-local-gemma-transcoders 全 26 层覆盖，d_in 2304 吻合）。#191 是 gemma-3 resid_post SAE 特征号，不跨模型——对照命题从"#191 因果身份"调整为"两账分离结构第三方重现"。
- 语言 branch：gemma-2-2b-it 中文能力弱，材料改**英文 is-a QA**（"Q: Is a {entity} a {class}? A:"），内容 token = Yes/yes，格式 token = \n。
- 模型快照：unsloth/gemma-2-2b-it（google gated 无 token 不可下；来源登记，不做逐位等同性检验——权重应与官方一致，风险自担登记）。transcoders：jushuai/circuit-tracer-local-gemma-transcoders（本地 D 盘）。

## 材料

4 条英文 is-a QA（2 TRUE + 2 FALSE，实体/类不同域：动物、水果、工具、家具），prompt 形如 "Q: Is a sparrow a bird? A:"，每条一张归因图（单 prompt 无批处理）。

## 归因设置（冻结）

- backend：nnsight（禁 TL backend）；attribute() 目标 logits：attribution_targets=None 自动显著集（含 Yes 与 \n），max_feature_nodes=10000，batch_size=512；dtype 先 bf16（显存：26 transcoders + 2.6B 模型），OOM 则 fp32+offload='cpu'，OOM 则减 prompt 长度，记 branch。
- 读出：graph.to_json() 后提取每 logit 节点入边 → top-16 特征节点（按 |边权|）；比较 Yes 路径集合与 \n 路径集合。

## 门（冻结）

- **G-SEP（主门，每条图独立）**：Jaccard(top16_Yes, top16_\n) ≤ 0.25 → 分离成立；≥ 0.5 → coupled_graph 分支（两路共用特征，格式/内容分离在归因图语言不成立）；0.25-0.5 → partial_overlap 分支。≥3/4 条图分离 → G-SEP PASS。
- 描述性（不设门）：Yes 路径 top 特征的层分布、每路特征数、两路径边权集中度（top1 占比）。
- 全部特征按 E1 记账（transcoder 特征可解释≠被使用）；图工具结果不替代原生引擎复算（E2 结论只对归因图语言负责）。

## 纪律

五段式；selftest：图 JSON 解析、top-K 边提取算术、Jaccard 计算、prompt token 化的末位读出位确认；smoke 1 条 prompt 验证端到端（显存、耗时、图非空、Yes/\n 均在显著 logit 集）；freeze 当场复制；改动重走四段。GPU 串行，预算 <2h。
