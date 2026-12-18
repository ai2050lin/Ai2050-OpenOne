**`DIRDOM_UNIFORM_NO_STRATIFY gemma`**：零 GPU（复用 P4387 raw_gemma；队列③）——gemma sum 臂逐 ks 分层检验：方向独占**无类分层混合**，与 qwen 弱吸引子类分层（P4388 逐 ks 极差 0.87-0.95）构成两极定案。
双门全过：**G-UNIFORM** g8 逐 ks dirwin sumP [0.981, 0.981, 0.995] 极差 0.014、sumM [1.0, 1.0, 1.0] 极差 0（全行口径，与 P4388 qwen 同构可比）；**G-AGREE** agree 行（dc==ep）conwin=1.0 双臂（sumP n=104/sumM n=208）=内容与方向一致时完美共存（与 qwen P4391 同构）。
登记（非门）：**g4 内容逃逸 dc 分层**——sumP dc2 行 con=0.173（dir 0.827）vs dc0 行 0.005/dc1（agree）方向 0.971；sumM 全 dc 行逃逸 ≤0.013——逃逸仅 pushP 侧+剂量依赖（γ=8 压制、γ=4 部分逃逸），dc2 行（内容类 2 与端点类 1 冲突）为唯一逃逸层。gemma delta 内容写入弱（donor_hit 池化 0.455-0.763 逐步，与 P4374 gemma donor_kd 0.551 未达门一致）——逃逸来源=delta 内容写入本身弱而非竞争失败。
**对照定案（三模型结构谱）**：强吸引子（gemma）=方向独占近均匀无分层；弱吸引子（qwen 轴 2）=类分层确定性混合（P4388/P4390 基线边际阈控）；共现竞争（qwen 轴 0 sum 臂）=agree 完美共存+conflict 构成主导二选一。
锚：A1 report gate 复算 dir dev 1.9e-05/con dev 3e-06/n_amb 精确；A2 push 臂位级纯度 1.0；A3 dc 构成 [52,26,78] 恒定。
