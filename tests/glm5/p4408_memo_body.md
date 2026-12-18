### P4408 — SAE D 段：qwen3-1.7b 参考字典管线验证（SAE_D_PIPELINE_VALID）

- 日期：2026-12-17 01:55 ｜ GPU：中量（42m48s，训练+评估一次通过） ｜ 判决：**SAE_D_PIPELINE_VALID**
- PREREG：tests/glm5/p4408_sae_d_PREREG_v1.md（v1.1 判决前勘误[readout 维度索引口径/checkpoint 频率]+v1.2 判决后勘误[EVAL_ROWS 4096/sha 对应声明]） ｜ 脚本：tests/glm5/p4408_sae_d_pipeline.py ｜ 产物：result/p4408_sae_d/（report.json+sae_final.pt+ckpt_2999/5999.pt）

#### 结论

P4318 提案 D→C 链 **D 段验收通过**——自训 TopK SAE 装置（不用 SAELens，P3998 环境阻塞教训）在 qwen3-1.7b layer 26 residual stream 上管线闭环：

- G-RECON：评估集（4096 行，文本行级 90/10 分离防泄漏）重构方差 **0.8810** ≥0.85 门
- G-DEAD：评估集零激活特征占比 **5.69%** <10% 门
- G-L0：TopK 构造固定 32.0（8000 步全程无漂移）
- 训练规模：8000 步 / 16.39M token 观测 / 语料 110082 文本 12.5MB chars（窄域，D 段定位=管线验证非正式字典，诚实边界维持）
- G-READOUT：8 个高频特征 top-8 激活登记（v1.1 勘误：记录为残差维度索引占位非 token id，特征→token 解码推迟 C 段装置）

#### 锚（全过）

A1 config 28 层/hidden 2048/vocab 151936；A2 采集点首 batch var 6518.06；A3 8000 步/16.39M 观测；A4 语料 110082 文本/12.5MB。

#### 方法学

- 流式采集直喂训练不落盘 activation（省磁盘）；mu 中心化+decoder 列范数归一+encoder 偏置装置
- transformers 5.x 兼容修复：layer forward 输出为裸 Tensor 非 tuple（hook 兼容双分支）
- selftest 修复三处：dec.weight 形状构造、no-grad 上下文归一、零列断言范围
- 判决前审查（训练运行中零 GPU 执行）：评估口径复核（分离/mu/门定义）+v1.1 勘误登记——「等待期审查」纳入标准流程
- 训练损失 5.69M→132K（43×降），L0 全程恒 32.0（TopK 构造稳定）

#### 理论接口与后续

- D 段管线验证通过 → **C 段（qwen3-14b/4b 正式字典）可提案**：需 50-200M 通用语料采集（在盘窄域不足）+装置复用（本相位脚本为模板）+特征→token 解码补全——proposed 状态待用户授权
- gemma 谱系采集（>3h proposed）维持待授权
- SAE 特征可读性登记：高频特征 top-8 激活谱已存 report.json readout 字段（维度索引占位）
