### P4406 — DIRECTION-LEVEL SPLIT DECIDER（SPLIT_INTERACTION_STRUCTURED_NO_GEO）

- 日期：2026-12-17 01:03 ｜ GPU：零（P4370 raw 复算+置换 50rep/dir） ｜ 判决：**SPLIT_INTERACTION_STRUCTURED_NO_GEO**
- PREREG：tests/glm5/p4406_split_decider_PREREG_v1.md ｜ 脚本：tests/glm5/p4406_split_decider.py ｜ 产物：result/p4406_split_decider/

#### 结论

P4405 遗留（为何有些方向落类集中有些分裂）定案——**分裂度=句箱结构化交互驱动，无几何决定子**：
- G-GEO-FAIL：P4375 五件几何特征（axproj_max/sum、pair_cos_max、u_inplane、dose_dir）对 split 全败——qwen max|ρ|=0.2053；gemma u_inplane −0.3510 贴边但 p=0.0489>0.01（多重比较下不显著）——分裂度是方向的随机身份性质，非几何函数
- G-KL-STRUCT：句箱条件分布对方向边际的 KL 强预测 split，rho **0.6394**（p=8.2e-5）/ **0.7494**（p=8.0e-7）——分裂大的方向=句箱条件分布结构化的方向
- G-KL-PERM：置换校准（方向内置换箱标签）obs med **6.8/3.5** ≫ null med **0.6/0.2**（比值 11×/17×，q95 3.8/3.0），超 q95 方向 **20/32、18/32**——句箱结构化真实非代数必然

#### rand 残差完整定案（P4370-P4406 链闭合）

方向决定落类分布骨架（main(dir) 69×/598×）→ 骨架内部分裂由句×方向交互的结构化成分驱动（KL rho 0.64-0.75，置换校准 20/32、18/32 方向显著）→ 分裂度无几何预测子（随机方向身份）→ 双峰效度=方向级分裂度（P4405 rho 0.485/0.815）。rand 臂读数=「方向随机身份×句交互结构化」的分层混合，读出非线性（P4404）与几何（P4375）均非决定子。

#### 锚（全过）

A1 geo max|ρ| 0.2053/0.3510；A2 rho(KL,split) 0.6394/0.7494；A3 KL obs med 6.8/3.5；A4 null med/q95 0.6·3.8/0.2·3.0；A5 超 q95 方向数 20/32、18/32。

#### 方法学

- **同义反复守卫前置执行**：候选特征「落类熵」实为 1−maxfrac 单调重述，勘察阶段即弃用；margin_std（qwen 0.318/gemma 0.113 跨模型不稳）登记不入门
- KL-split 代数耦合声明（split=0 强制 KL=0 点分布）+置换校准拆分「结构化成分」vs「边际分裂的代数必然」——G-KL-PERM 门测前者
- selftest trap 修三处：pooled uniform 的 split=2/3 非 0（断言修正）；dir_kl 提前引用需 trap-2b（split=0⇒KL=0 耦合验证）；smoke 变量残留
- P4375 五件特征工具直接移植（方向 u 重建 rng 同款）=零 GPU 相位标准做法

#### 理论接口

律 2 v3.18 ⑨ rand 残差链条闭合：双峰机制=方向级落类分裂（决定子=句×方向交互结构化成分）——rand 臂图景并入分层混合家族第四例（⑦‴类分层/P4403豁免双层/P4405交互调制/本相位结构化分裂）；「方向随机身份无几何预测子」=rand 注入方向与类几何解耦的最终形态。
