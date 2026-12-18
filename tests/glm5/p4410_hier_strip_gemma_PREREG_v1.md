# P4410 PREREG v1 — gemma 谱系采集：P4246 gemma 版（HIER_STRIP 移植，补 AXIS 格）

冻结时间：2026-12-17 02:16 ｜ GPU：中量（gemma-3-4b 全层采集 ~20-40min + 离线置换 CPU ~1-2h） ｜ 目标相位：P4410 ｜ 依据：P4318 proposed 项「gemma 谱系材料采集（P4246 gemma 版，补 AXIS 格）」，2026-12-17 02:08 用户指令授权（本轮两长任务之二）

## 定位与诚实边界

- **目的**：P4306 登记的 AXIS_NA（gemma 谱系轴对齐完全未检验）补格——在 gemma-3-4b 上采集 P4245 层级谱材料（428 行 + 208 锚行），建谱系轴，跑 P4246 剥离后层级谱精测（Q1s/Q2s/Q3s）。
- **装置 = P4246 已验证代码路径薄适配**：复用 p4246_hier_strip.py 全部函数（build_rows/material_check/ga0/capture/load_bundle/verdict/strip_axes），仅 monkey-patch LAYERS=34（gemma-3-4b）并换引擎 kv_bf_gemma3.Engine（接口子集 t/tok/decoder/block/rope/qkv/attention/mlp_hidden 已核对兼容，P4306/P4314/P4315 先例）。
- **GA1 不适用登记**：P4246 的 G-A1（重采集 vs P4245 冻结 npz |cos|>0.999）在 gemma 上无先验冻结参照（gemma 从未跑过 P4245）——降级为 G-A0 双采集逐位恒等（dev=0）唯一装置锚；跨过程复制性留待后续第二次采集另相。
- **AXIS 格判读**：本相位产出=gemma 谱系轴存在性/几何判定（Q1s/Q2s/Q3s 三门，同 P4246 阈值），关闭 P4306 AXIS_NA；与 glm/qwen 判决（HIERSTRIP_INDEPENDENT_ENCODING_NESTED_DISTANCE_MONOTONE）作跨模型对照，不预设同构。

## 装置

- 模型：gemma-3-4b-it（kv_bf_gemma3 引擎，流式 shard 装载，MLP gelu_pytorch_tanh，q/k per-head RMSNorm before rope；sliding window 在 seq<1024 下不激活——P4306 先例）
- 材料：P4245.build_sentences()（428 行：leaf/dom/super/base/ctrl）+ 每实体 2 锚行（X是一种东西。/X是一种事物。）= 636 行
- 采集：全 34 层末列 f32，CHUNK=48，states_gemma.npz
- 判决层：L33（末层末列，同 P4246 口径 LAYERS-1）
- 置换：Q1s/Q2s 400/域、Q3s 2000，seeds 4410+{0,1,2}（v1 登记注：P4246 用 4246+{0,1,2}，gemma 版换 seed 为相位号派生——置换零分布与 seed 无关性由 null 容量保证，门阈值不变）

## 门

| 门 | 定义 | 判据 |
|---|---|---|
| G-A0 | 双采集逐位恒等（前 8 行两遍） | dev == 0.0 |
| G-MAT | 材料回读（tokenizer roundtrip 全 636 行+锚词） | 全过 |
| Q1s/Q2s/Q3s | 同 P4246 机械阈值（域≥4 COMPRESSIBLE / NESTED / 距离单调） | 描述性执行（无先验预期登记） |

## 判决表

- G-A0+G-MAT 过 → 谱系判决 `HIERSTRIP_GEMMA_{Q1s}_{Q2s}_{Q3s}`（机械执行）
- G-A0 败 → 仪器不稳定，装置修复另相
- Q 三门结果并入分层混合家族跨模型对照表（glm/qwen/gemma 三点谱系几何）

## 方法学守卫

- 引擎接口先例核对（P4306/P4314/P4315 同引擎同口径）——不新写架构代码
- material_check SentencePiece roundtrip 全量断言（gemma 分词差异敏感，P4306 排除率教训）
- 先落盘纪律：states npz + meta 先落盘再跑离线判决（判决崩溃可 replay）
- GPU 串行：C 段（P4409）训练完成后执行（本相位脚本先行落盘+CPU selftest）
