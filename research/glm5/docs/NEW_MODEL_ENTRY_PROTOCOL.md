# 新模型入门协议（New-Model Entry Protocol）v1 [2026-12-11 15:05]

> 来源：P3962（D2 Qwen3-14B 跨模复现）+ P3963（D3 补偿对照/温度/NF4）+ P3964（D4 剂量异质性/位移归因）。任何新模型进入偏置场研究时，按本协议三件套执行，产出与 GLM4-9B / Qwen3-14B 系数表（THEORY_DECOMPOSITION_v2.md）对齐的新列。

## 0. 前置纪律（不满足不开跑）
1. 引擎：层流引擎（逐块加载）优先于整模量化；接口需暴露 `decoder.embed_tokens / rope / block(b) / qkv / attention / mlp_hidden / logits`。
2. `add_special_tokens=False` ⇒ 位置 0=首 token（3950 定案）。
3. 左填充判据恒为 `(pos==0)&vb`；答案位=width-1。裸 `pos==0` 会命中 pad 列（已四次发生：3954/3955/3962/3963）。
4. 材料逐字冻结：NEUTRAL 32 句（p3954）、NP 前缀 32 token 往返断言（p3962 make_prefix）、ISO0 实体表。
5. 同模型单卡串行；>3h 须先授权。
6. ratio/margin 类度量的分母必须加噪声地板（G-P1a 教训：rest≈−0.005 近零负值致门误判）。
7. 分布级度量（max-cos/dlogit 均值）先测对照再下结论；解码折混淆须类内分层折+折平衡断言。

## 1. 第一件套：D2 裁决集（现象三问）
| 步 | 内容 | 通过判据 | 记账 |
|---|---|---|---|
| A1 pos0 谱扫描 | 层 0-11 MLP HH 的 pos0/其余位置均值表（ISO0/NP32/NP32RAND/NEUTRAL 四材料） | 存在单单元 pos0 放电 ≥100 且 ISO0/NEUTRAL top1 ratio ≥10 | L*、jmax、top16/rand16 冻结入 report |
| A2 KO 方向 | NAT vs KO1/4/16/64/RAND 中性 loss | KO 家族净账符号（+有害/-有益）与 RAND 干净（\|d\|<0.02） | Φ_pos0 系数 c₁ 符号按模型登记 |
| A3 生成改写 | greedy 24 token，NAT/KO16/KO16RAND | div_frac KO−RAND ≥0.25、KO ≥0.5、RAND ≤0.4、gen_ce 带内 | 内容转向偏置场跨模存在性 |

## 2. 第二件套：D3 位移与补偿分离
- B1 逐层 pos0 残差位移曲线 D(l)（NAT/KO16/KO16RAND 三臂，post-attn 残差）。
- **B2 归因（P3964 增补）**：残差流增量分解 Δattn(l)/Δmlp(l)（pre-attn xb、post-attn pp、post-MLP out 三点捕获；线性 ⇒ D 增长=增量累加）。末期窗（层 30-39@40 层模型）单模块占优 ≥70% 记「集中型」，否则「弥散型」。
- **结论模板**：位移幅度 ≠ 补偿状态（3963 定案）。补偿只以账目差分定义（teacher-forced loss / 生成质量），几何曲线仅作形态学描述。

## 3. 第三件套：精度三件套（NF4 可行时）
- C1 现象存活检查：量化模型下 top 单元 pos0 放电是否保留（3963：NF4 下 #6972 pos0=8064≈bf16 8128）。
- C2 patch 生效检查：KO 后 logit 级扰动 max\|dlogit\| 记录。
- C3 净账塌缩检查：量化下净 CE 效应 vs 原精度（3963：+0.196→+0.0001 聚合抵消）。**机制账目结论必须原精度登记；量化仅可支撑现象级结论。**

## 4. 产出对齐
每新模型产出：c₁ 符号、KO4/KO16 净账、剂量曲线（KO1→KO32）、单单元符号谱（16 个）、超加性指数 S4、Δattn/Δmlp 形态、转向率（greedy+CRN T=0.7）、NF4 三件套（如适用）→ 并入 THEORY_DECOMPOSITION 系数表新列。

## 5. 已知引擎差异速查
| 差异 | GLM4-9B | Qwen3-14B |
|---|---|---|
| 层/宽 | 40×4096 | 40×5120 |
| KV 头 | MHA 32 | GQA 8 |
| tie embeddings | 是 | 否 |
| pos0 巨放电单元 | L4 #8833 家族 | L6 #6972 |
| KO 净账 | −0.1485@KO4（有益） | +0.196@KO4（有害） |
| 转向率 | 81-92%（greedy/CRN） | 59.4%（greedy）/79.7%（CRN） |

## v1.1 增补（P3967 回填，2026-12-12 00:05）

入门三件套升级为**四件套**（D7 新增第四件）：

4. **方向地形件**（D7 协议）：末期 MLP 层捕获逐句 off=(NAT−KO)@pos0，测
   ①角度调谐曲线（垂直平面旋转 θ∈{15,30,60,90}×2-3 平面 + 180° 镜像，范数恒 |off|）；
   ②剂量曲线 α∈{0.25,0.5,1,2}；③随机方向族 3 种子一致性；
   ④Δ 单元组 KO（|dHH|×down 范数 top16/top4 + 随机对照）——清偿/伤害极性的单元级载体。
   判读：γ_model 符号由 ①镜像坡位置 + ④单元 KO 极性 双重登记。
   参考实现：tests/gpt5/p3967_d7_direction_terrain.py（复用 p3966.loss_forward_inj）。

引擎差异提醒：kv_bf_glm9 与 kv_bf_qwen14 属性面不完全一致（inter 曾缺失），
新模型引擎接入后先跑 `python -c "import engine; e=engine.Engine(); print(e.inter)"` 类探针再写实验脚本。

## v1.2 增补（P3971-3973 回填，2026-12-12 02:00）

1. **首内容位协议（3971 定案，修订「位置 0」表述）**：巨放电=首内容位属性，
   非绝对位置 0。强制 BOS 模型（gemma 族）必须带 BOS 跑带内协议（无 BOS 的
   「统一协议」会使模型严重带外：gemma NAT 9.15 vs 带内 5.11，机制结论全部
   不可裁）。内容位判据 (pos==1)&vb。
2. **双扫描登记**：新模型入门先做 pos0 与 pos1 双扫描（A1 步扩充），按最强
   族定锚，再冻结 KO/注入锚点（3971 锚点错位教训：弱族锚 KO 使整轮 INDETERMINATE）。
3. **带内对照前置（OOD 纪律）**：任何「机制缺位」结论前，先测带内 NAT loss
   对照；带外塌缩（Θ 分离 0.002 vs 带内 0.485）不构成缺位证据。
4. **生成端协议 v2（3973 教训）**：
   - CRN 特异性有前置条件=首 token 分布尖锐度：先测 NAT 的 T0.7-ce/greedy-ce
     比值，比值显著 >1（短 prompt 平分布）时 CRN 分母失效（gemma 短句两臂
     div_frac 均 1.0），须改用 NP 长前缀材料或报 greedy 为主度量。
   - 转向率解释限「内容轨迹改变」；NEUTRAL 短句直续的 RAND 基线偏高
     （0.31 vs GLM NP32 0.28/Qwen 0.11），gap 门边缘过门时登记「边缘」。
5. **调谐门按 γ 符号条件化**：γ<0 判「镜像最陡+单调梯度」；γ≥0 判「near<far」
   （3972：有益域数值序翻转但梯度在）。
