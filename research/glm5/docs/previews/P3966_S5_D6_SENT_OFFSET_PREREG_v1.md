# P3966 (S5/D6) 预注册：逐句 offset 三臂重定位 + 末层伤害源单元定位 v1 [2026-12-11 16:10]

## 背景与问题
P3965 用均值 offset 注入得到「末期 MLP 增量极性跨模相反」候选定案，但三重混淆未除：①均值向量（逐句方差未对齐）；②无幅度匹配对照（效应可能纯为注入扰动）；③「伤害源」停留在层级未到单元级。本轮三件事逐一清除。

## R1：逐句 offset × 三臂（分离方向内容 vs 幅度扰动）
offset 逐句化：off_i = NAT_out_l@pos0(i) − KO16_out_l@pos0(i)（每句各自的恢复向量）。三臂（每句独立构造）：
- OFF：off_i（恢复向量）
- RAND：随机方向向量，范数=‖off_i‖（幅度匹配、方向随机）
- SHUF：off_i 的维度随机置换（幅度分布匹配、结构打乱）
臂（teacher-forced，NEUTRAL 32 句，3955 CE 口径）：
- Qwen（L6/top16）：NAT、KO16、KO16+OFF38、KO16+RAND38、KO16+SHUF38、KO16+OFF37、NAT+OFF38
- GLM（block4/top16g）：NAT、KO16、KO16+OFF36、KO16+RAND36、KO16+SHUF36、NAT+OFF36

### 门
- **G-D6a（方向内容有效）**：峰层 |d(OFF) − d(RAND)| ≥ 0.03（GLM L36 与 Qwen L38 各判；两模型至少一侧成立即记录哪侧）。OFF≈RAND ⇒ 3965 极性结论降级「扰动伪影候选」，如实登记。
- **G-D6b（维度结构有效）**：峰层 |d(OFF) − d(SHUF)| ≥ 0.03。SHUF≈OFF ⇒ 效应来自分量幅度分布（总能量）而非维度结构。
- **G-D6c锚（协议锚）**：GLM NAT 逐位=4.0336（±0.001）、d(KO16)=−0.1078±0.005；Qwen d(KO16) 与 3965 口径一致（本 phase 全程用 3955 口径，Qwen KO16 预期 ≈+0.1385±0.02——3965 实测值作为同口径锚）。
- **G-D6d（注入自身噪声复查）**：|d(NAT+OFF)| < 0.03 于两模型（3965 FAIL 项；逐句化后复测）。

## R2：Qwen 末层伤害源单元级定位
单元选择：捕获 NAT 与 KO16@L6 条件下 L37 的 HH@pos0（32 句均值差 Δ(u)），得分 score(u)=|Δ(u)|×‖down_proj.weight[:,u]‖（单位输出贡献范数），取 top16（记录于 report）。
叠加臂（在 KO16@L6 基础上）：KO16+KOΔ16@37（联合）、KO16+KOΔ4@37（top4）、KO16+KORAND16@37（随机 16 对照，从 inter 均匀抽）。
- **G-D6e（伤害源单元承载）**：d(KO16+KOΔ16@37) < d(KO16) − 0.03 且 d(KO16+KOΔ16@37) < d(KO16+KORAND16@37) − 0.02。反向 ⇒ 伤害源假说单元级证伪，登记 Δ 单元的实际账目符号。

## R3（无 GPU）：THEORY v3 草案（结果出来后写，γ_model 因果闭环）。

## 资源与纪律
- 单模串行 Qwen→GLM，预计 ≤30 min；(pos==0)&vb；KO=HH 置零；逐句 offset/RAND/SHUF 构造细节与范数统计写入 report。
- selftest 合成用例：SHUF 保范数保分量分布、RAND 范数匹配、双 KO 层叠加、双列 CE 掩码。
