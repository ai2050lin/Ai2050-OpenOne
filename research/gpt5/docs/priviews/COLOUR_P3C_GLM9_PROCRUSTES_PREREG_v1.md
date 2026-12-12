# COLOUR_P3C_GLM9_PROCRUSTES_PREREG_v1（Phase 3840，P3b D16 门缘重开·预注册档）

**日期**：2026-12-09 02:50（GPU 轨道，GLM-9B bf16；预计总时长 <15 分钟，低于 3 小时授权线）
**上一轮**：P3b（Phase 3838）MIXED（D16 门缘）——pooled 0.6016（门上 0.0016）、**臂内近完美 1.0/0.99、跨臂迁移崩（base→conflict 0.125 不超 p95 0.1797）= arm-locked geometry 主题候选**。

## 问题
跨臂迁移崩是否由两臂发射位几何坐标系的正交旋转造成？若「旋转」假说成立，Procrustes 正交对齐两臂 taught 色质心坐标系后，跨臂最近质心读出应大幅恢复；若不恢复，则迁移崩=内容重编码（两臂几何非同构），「被动印记随上下文格式重写」升级。

## 设计（预注册冻结）
- **材料**：与 P3b 逐字同源——C21 归档 questions.jsonl 两臂（base + conflict-ask-en）共 256 行，label=taught（11 类）。前向采集发射位 L39（主）与 L20（剖面）残差流，**本次落盘原生 fp32 npz**（采一次多次分析：arm/case_id/taught/H_L39/H_L20/bc/winner 全存）。
- **对齐方法**：各臂 11 类质心 C_A、C_B ∈ R^{4096×11}；Procrustes 禁反射版 R = UV^T（M=C_A^T C_B=UΣV^T，fp64），主指标；反射允许版（R=U V^T 不校 det）并列剖面。
- **主终点**：base 样本经 R 投影后对 conflict 质心最近邻（欧氏）分类 acc，及反向（conflict→base）；对齐前 acc（P3b 复算一致性门：与 P3b report 中 transfer acc 差 ≤0.01）。
- **零分布**：标签置换 ×200——置换 base 臂 taught 标签 → 质心重算 → 同管线对齐+NN → p95（零分布覆盖对齐程序本身）。
- **程序 sanity 对照**：base 质心乘随机正交 Q 后对齐回 conflict——对齐程序应恢复 ≈1.0（合成 selftest 覆盖，实数据跑 1 次并列）。
- **剖面**：奇异值谱 σ（主角度分布）；同臂 split-half 对齐基线（base 奇偶半质心互对齐 NN acc，同格式自对齐上界参照）；L20 同款全管线；反射版。
- **技术门**：①γ 语义硬门 'w'（P3a/P3b 同款）；②rmsnorm identity ≤0.15（bf16 ulp 地板）；③行为锚 winner==C21 归档 anchor_winner 256/256；④R 正交性 max|RR^T−I|<1e-8（fp64）；⑤11 类质心两两距离均>0（非退化）。

## 判决树（按序）
1. **TECH-FAIL**：任一技术门失败——禁解读。
2. **NOT-ROTATION（E1）**：两方向对齐后 acc 均 ≤ 各自置换 p95——跨臂几何不可同构对齐，迁移崩=内容重编码（arm-locked 的强形式：被动印记随上下文格式重写，非坐标旋转）。
3. **ROTATION-ACCOUNTS（E1）**：至少一方向对齐后 acc ≥0.60 且提升量（对齐后−对齐前）超该方向置换 p95——旋转主导解释迁移崩。
4. **ROTATION-PARTIAL（E1）**：至少一方向提升超置换 p95 但对齐后 <0.60——旋转解释部分。
5. **MIXED（D16）**：其余。

## 剖面（无门）
σ 谱形状（少数主轴 vs 平坦）；split-half 基线 vs 跨臂对齐后；L20 对齐行为；反射 vs 禁反射差。

## 账本
P3b 门缘重开属 D16 预注册档（同子空间允许）；本轮判决非 D16 则 E+1。跨模型复验家族计数不变（本轮非跨模型轮）。

## 硬伤预告
质心对齐只用 11×4096 信息估计 4096² 自由度的旋转——对齐在 11 维子空间外欠定，恢复率上限受质心张成子空间约束（如实并列）；置换 p95（200 次）分辨力有限；单 ckpt 单材料域，结论限 C21 域发射位 L39/L20。

## 事故记录
（无）

## 修订记录（freeze 前，selftest 驱动）
1. **主口径改为 LOO 质心**：selftest 发现全质心 NN-acc 存在样本自含偏差（x_i 是自己类质心成员，−x_i/6 项使 NN 系统性偏向本类）+ Procrustes 行对应保持，纯噪声合成数据即给出 acc 0.93——全质心 acc 不构成干净检验。主终点改为 **LOO 质心管线**（每个样本用去 i 质心构型对齐后 NN，消除自含）；全质心 acc 降为剖面（并列展示自含偏差量）。
2. **零分布改为置换 test 臂标签**：置换 yb → test 质心与 train 几何脱钩 → 同 LOO 管线 ×200。置换 train 标签的版本被 selftest 否决（置换不改变 train 构型，对齐仍高 acc，属程序自洽性假象）。
3. **P3b 一致性硬门（≤0.01）删除**：P3b transfer 为 logistic 口径、P3c pre 为 NN 质心口径，属不同读出族，不可硬门；改为 tech 内并列记录（p3b_transfer_logistic vs p3c_pre_nn）。
4. 判决树中 acc 一律指 LOO acc；新增剖面 rms_real（对齐后质心构型残差）与 σ 谱并列。
5. **主检验重构为双终点**（selftest 二次否决）：LOO-acc 对置换-yb 零分布仍 1.0——根因是 Procrustes **行对应保持**：对齐保证 Ca[j]R 落在 Cb_perm[j] 附近的刚体最优位，样本类内结构使 NN 命中行对应位，acc 高与「共享结构」无关（纯噪声即复现）。最终口径：**(A) 构型级** rms_real vs 置换-yb RMS p95（真共享形状 ⟺ 残差显著小）；**(B) 样本级** LOO acc vs **行打乱对照** p95（打乱 Ca 行对应后对齐——对应关系假象被破坏，chance=1/11）。判决树：NOT-ROTATION=双不显著；ROTATION-ACCOUNTS=双显著且 LOO≥0.60；ROTATION-PARTIAL=双显著但 LOO<0.60；其余 MIXED。合成自检：真旋转 loo=1.0/rms=0.057≪23.9、独立结构 loo=0.109、纯噪声 loo=shuf=0.0909=chance。
6. **联合子空间化**：全部计算限于两臂质心联合子空间（维 r≤22，SVD 基 P，正交性门 1e-6，投影保质心断言 1e-6）。理由：4096 维 Procrustes 11 锚欠定（4096² 自由度）且子空间外分量=两臂共同上下文噪声（D15 先扣无关方向）； smoke 实测 4096² fp64 SVD 每次数十秒 × LOO×置换不可行。硬伤预告第 1 条（欠定）由此解决；技术门新增 subspace_dim 记录。
