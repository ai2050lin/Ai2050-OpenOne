### P4404 — RAND-ARM READOUT-NONLINEARITY DOSE TEST（NLIN_MODESPEC_NOT_BIMOD_DRIVER）

- 日期：2026-12-17 00:52 ｜ GPU：小（rand γ∈{1,2,4} 阶梯采集 双模型 ~20s） ｜ 判决：**NLIN_MODESPEC_NOT_BIMOD_DRIVER**
- PREREG：tests/glm5/p4404_rand_nlin_PREREG_v1.md（v1.1 分母/nl_hi 口径明确化+v1.2 round4 排秩勘误，标定值不变） ｜ 脚本：tests/glm5/p4404_rand_nlin_dose.py ｜ 产物：result/p4404_rand_nlin/

#### 结论

F-NLIN 候选二审定案——**读出非线性存在、量级模型特异、但非双峰驱动者**：
- G-NLIN-EXISTS：双模型大信号子集（|Δ(1)|>1 逐元素）倍增偏差 med qwen **0.2944** / gemma **0.1475**（≥0.10 门）——线性读出假设在 rand 臂 dose 域被否证（Δ(γ) 显著不∝γ）
- G-NLIN-MODESPEC：qwen/gemma nl 比 **4.63**（≥2 门）——读出非线性量级模型特异（qwen 0.4760 vs gemma 0.1029），与 P4387 方向压制模型特异、P4400 逃逸 qwen 特异三线汇合
- G-BIMOD-LINK：spearman(nl, acc78) qwen **−0.1472**（p=0.42）/ gemma **−0.2604**（p=0.15）均 |ρ|<0.35——非线性度不预测双峰
- G-BIMOD-LEVEL：qwen 双峰行 vs 中间行 nl 差 **−0.0863**（反向，<0.10 门）——双峰行非线性度不更高

#### 锚（v1.2 后全过）

A1 装置锚 γ=8 重算 vs P4370 raw 逐位 dev=0（双模型）；A2 qwen nl_hi 0.2944；A3 gemma nl_hi 0.1475；A4 rho qwen −0.1472/gemma −0.2604。

#### 方法学

- 剂量域口径强于 P4378 句级口径：P4378 测「线性预测器可分性」（sent_gap 0.147 败），本相位直接测读出函数倍增一致性（Δ(γ)∝γ 假设检验）——结论从「F-NLIN 败」精化为「非线性存在但与双峰解耦」
- PREREG 两连勘误（v1.1/v1.2）均为标定-脚本口径一致性修正（分母=外推预测幅/逐元素 mask/round4 后排秩），标定值与判决不变——勘察-正式脚本同口径纪律的执行案例
- nl_hi 大信号子集先行（|Δ(1)|>1）防小信号分母伪非线性；γ=8 塌缩区仅作装置锚不入指标

#### 理论接口

律 2 v3.18 ⑨ rand 残差：三候选收窄——F-NLIN（token 级读出非线性）剂量域二审否证为双峰解释，但**读出非线性本身存在且模型特异**（新事实登记：qwen 读出饱和度 4.6× gemma，与 P4309 TRANSFORM_NONLINEAR_CONFIRMED 呼应）；双峰残差解释剩余两候选（全维基线位形 F-BASE 弱证据/方向×句交互），方向×句交互=下一攻击项。
