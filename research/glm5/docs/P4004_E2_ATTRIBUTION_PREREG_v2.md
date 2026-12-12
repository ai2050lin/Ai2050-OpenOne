# P4004 / E2 预注册 v2：circuit-tracer 归因图——格式/内容两路分离 + #191 跨字典身份

## v2 回切（资产勘验结论）

1. jushuai/circuit-tracer-local-gemma-transcoders **验明不含权重**：根目录 layer_N.pt 与 features/layer_N.pt 逐字节相同（md5 前 1MB 一致、大小同 161762478），内容为长度前缀+gzip 记录流的 Neuronpedia 特征元数据（examples_quantiles…），非 safetensors。该降级路线作废。
2. **回切 gemma-3-4b-it 原方案**：mwhanna/gemma-scope-2-4b-it 的 transcoder_all/width_16k_l0_small 为 circuit-tracer 兼容格式（config.yaml + 34 层 layer_N.safetensors 全覆盖，feature_input_hook=mlp.hook_in / output=hook_mlp_out），本地 curl 直链下载（跳过 features 元数据，登记）。模型=本地 models/hf/gemma-3-4b-it。**科学问题恢复原版**：归因图验证 #191 因果身份 + 格式/内容两路分离。
3. gemma-2-2b-it 方案相关 branch（model_switch/语言切换）撤销，仅留执行史。

## 材料（同族 P4003）

4 条中文 is-a QA（p6c TRUE_L1 前 2 行 + FALSE 2 行，与 P4003 同族材料），prompt 以 '答：' 结尾，读出位=行末。内容 token=是/否，格式 token=\n（P4003 已实测 NAT argmax='\n' 0.656、内容二元命中 0.53——两层分离基线事实）。

## 归因设置（冻结）

- backend nnsight；attribute(attribution_targets=['是','否','\n']) 显式目标（保证目标在图中）；max_feature_nodes=10000；batch_size=512。
- dtype bf16 优先；OOM → offload='cpu'；再 OOM → 缩 prompt（记 branch）。
- 单 prompt 无批处理，4 图。

## 读出与对齐设计

- 每图提取：目标 logit 节点（是/否/\n）的入边 top-16 特征源（按 |边权|，零权过滤）。
- **跨字典桥接（E1 记账）**：P4003 的 L29 resid_post SAE（本地）w_dec[191]（2560 维）与 34 层 transcoder 全部特征 decoder 方向（16384×34×2560）算余弦，取每层 top1 邻居（cos≥0.3 才记）；归因图中邻居出现位置与权重记录。纯描述性，无硬门（跨字典对齐弱先验，硬门易假阴）。

## 门（冻结）

- **G-SEP（主门）**：Jaccard(top16_是, top16_\n) ≤0.25 为分离；≥0.5 coupled；≥3/4 图分离 → PASS；多数分离 → majority_only 分支；否则 no_separation。
- FALSE 行内容目标='否'，同门。
- 全部特征 E1 记账；归因图工具结果不替代原生引擎复算（结论只对归因图语言负责）。

## 纪律

selftest：Jaccard 算术、top_sources 列定位（torch 版）、logit_targets 匹配；freeze 当场复制；smoke 1 图验证端到端（显存/耗时/图非空/三目标在图中）；改动重走四段。GPU 串行预算 <2h。
