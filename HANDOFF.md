# HANDOFF — GLM5 可解释性研究交接（2026-12-15 07:30）

> 面向下一个接手的 agent。读完全文即可继续工作，无需回溯历史对话。
> 注：本文件曾于 2026-12-14 22:15 因 `open('w')` 先截断后校验的事故被清空后重建；权威记录 `research/glm5/docs/AGI_GLM5_MEMO.md` 未受影响。

## 0. 一句话现状

**max_phase=4254（理论 v3.27 现役+INVENTORY v1.7），GPU 空闲。现状：P4248 清账评估 → P4249 T10 CLOSED_WITH_REFRAME → P4250 T14 加强（维持）→ P4251 T4 CLOSED_WITH_REFRAME → P4252 CLASS_ATLAS_MAP[行业线]（判决 `ATLAS_SHARED_EUCLIDEAN`：18 节点概念角度几何跨模型 Mantel ρ=0.824=第三个跨模型不变量级结果；spearman-with-ties 枚举顺序教训）→ P4253 T6 补偿级联收口（判决 `T6_PARTIAL_STRENGTHENED`：COMP4 钳回升罚 0.8075=MLP 补偿集中[7361 独占 64%]；**级联二分** attention 100% 下游/MLP 75%+25% 独立；双域冗余 −0.18；编号勘误 4252→4253）→ P4254 T7 收口（零 GPU，判决 **`T7_CLOSED_ALLCLEAN_HOLDOUT_SURVIVES`**：①差分通道三模型全 CLEAN[gemma 深带×三句式族 |z|<0.9]；②类内置换留出门 T3 句式 glm 13/13、qwen 10/13 存活=P4112 硬伤①清偿；③**P4106 GEMMA_ABSENT 伪影直接逐层复现**[重算深带 z 2.25-2.69 vs 伪影 ≈0，与 P4110 修正线 dev≤0.034]；登记异常=qwen T2 句式实体特异 0/13 全消失[句式族条件化候选]；T7 PARTIAL→CLOSED）。唯一现役记录=`research/glm5/docs/AGI_GLM5_MEMO.md`。**

## 1. 三线定位

- **T 线记分**：D4 ✅、D2 ✅、L2 CLOSED_WITH_REFRAME、D5 PARTIAL、T3 PARTIAL。
- **理论现役**：`research/glm5/docs/previews/THEORY_COMPOSITION_v3.27.md`（层级角度度量几何定案+帧共项剥离协议+口径限定；v3.26 增量并入）。
- **定理清单现役**：`research/glm5/docs/previews/THEOREM_INVENTORY_v1_7.md`（P4249 T10 CR+P4250 T14 补注+P4251 T4 CR+P4253 T6 精化+P4254 T7 CLOSED；CLOSED 5+CR 3/OPEN 0/PARTIAL 6；清账队列余=T8→T15→T9）。
- **机器**：kv_bf_qwen14（Engine.logits=lm_head(norm(h))）、kv_bf_glm9；模型 `models/hf/Qwen3-14B`（eps 1e-6, batch 48）、`models/hf/glm4-9b-chat-hf`（eps 1.5625e-07, batch 72）。
- **读出口径**：U = g[None,:]⊙W[cand_ids]（cand=PARENTS 首 token）；proj = (rmsn(h_arm)−rmsn(h_base)) @ W_eff.T，W_eff=g⊙W[cand]；max6=other 6 行 max；行为分离=配对差 med（same−rand）。

## 2. 纪律

- 五段式：memo_phase.py 取号 → PREREG 冻结 → selftest → freeze(sha256) → smoke → main → 判决 → MEMO append → HANDOFF 更新 → 工作日志。
- 取号后第一步：从冻结 report/npz 核对门值量级（门常量口径须与 PREREG 主判据一致——配对差 med vs 中位数差）。
- GPU 串行；≤3h 直接跑，超时进 proposed；capture 态一律 float32；供体态 fp32。
- 脚本路径一律 `os.path.dirname(os.path.abspath(__file__))` 锚定。
- memo_phase append 后核验 `grep -c "Phase XXXX" MEMO == 1`。
- 门常量改动 = PREREG 修订登记（版本号+理由+判决稳健性），禁 gate-shopping。

## 3. 环境与机器

- Python：`C:/Users/Admin/.workbuddy/binaries/python/versions/3.11.9/python.exe`
- 工作目录：`D:/AI2050/Ai2050-OpenOne`；脚本 `tests/glm5/`；产物 `tests/glm5/result/<phase>_<name>/`；临时补充脚本 `tests/glm5_temp/`。
- 后台长任务禁 shell `&`（SIGHUP）；GPU 任务用 run_in_background。

## 4. next 队列（按序）

### ① Q1 绑定参数级存储定位 ✅ P4237（判决 BINDING_DISTRIBUTED_CROSSLAYER，详见 MEMO Phase 4237）
- 验收交付：绑定参数地址清单=**空**（K/V 键侧无单点地址）+ 重置因果账
  （Stage0 双读出对照表 report_stage0.json）。
- 后续可选升级（PREREG v1.2 预案）：低秩子空间重置协议（若需追击分布式子空间
  结构）；或将键侧结论并入理论 v3.25。

### ② 理论 v3.25 ✅ P4238（详见 MEMO Phase 4238 + previews/THEORY_COMPOSITION_v3.25.md）

### ③ 下一主线评估 ✅（2026-12-15 03:50，理论收敛检查完成）

**结论：理论未饱和，主线下轮=挂起项清账（选项 a），按「关闭 PARTIAL/OPEN 定理的边际价值」排序；选项 (b) 低秩子空间重置协议为清账后的新主线候选；(c) 收官整理过早。**

依据（THEOREM_INVENTORY v1.5 + 理论 v3.25 双账本核对）：
- **swap/绑定线已收敛**（v3.25：七环+第八环，行为级+参数级双闭合；剩余升级=低秩子空间追击，可选非紧迫）。
- **但定理账本未饱和**：INVENTORY v1.5 = CLOSED 4 / **OPEN 1（T12 gamma 谱）** / **PARTIAL 10**，每条带显式可证伪条件=结构化 backlog：
  - T12 OPEN→统一口径复测即可判决（低成本）；
  - T13 剩余开放（更大 null 下神经元特异消失？）→ **qwen 簇级 KO 跨模型第三点**直接关闭；
  - T8 剩余开放（qwen/gemma 因果链移植）→ P3998 gemma 线相关（环境阻塞维持挂起）。
- **清账顺序建议**：
  1. **T12 gamma 谱统一口径复测**（OPEN 收口，零/小 GPU）；
  2. **qwen 簇级 KO**（跨模型第三点，关闭 T13 开放项+写入链跨模型收口；GPU 中等）；
  3. **账目批处理**（零 GPU 一次清）：LEDGER 死链 / MASTER_TABLE@p3968_s6 / 4119 撞号择期
     / 挂起清单勘误（见 ④）；
  4. 63 臂覆盖算子闭环：触发条件未满足（qwen 簇 KO 未做/第三模型未接/TENSE 垂直分量机制未解），维持挂起；
  5. P3998：环境阻塞（SAELens venv 从未安装），维持挂起；
  6. 清账完成后 → **(b) 低秩子空间重置协议立项**（P4237 PREREG v1.2 预案，与第八环衔接，v3.26 候选）。

### ⑤ 挂起项维持（2026-12-15 05:00 更新）
- **本轮已清偿**：
  - ~~T12 gamma 谱 OPEN~~ → P4239 收口 CLOSED_WITH_REFRAME（INVENTORY v1.6）；
  - ~~qwen 簇级 KO~~ → P4240+P4241 完成（分布式否定跨模型第三点闭合）；
  - ~~4119 撞号~~ → 双标题已清除（MEMO 34535 行）；~~LEDGER 死链~~ → 勘误注记；
    ~~MASTER_TABLE 引用~~ → 确认已于 12-14 修复。
- **维持挂起**：
  - P3998（SAELens 6.x+gemma-3-4b；venv 从未安装=环境阻塞，待 gemma 线重启确认；
    关闭 T8 qwen/gemma 移植开放项）；
  - 63 臂 qwen 闭环（触发条件部分满足：qwen 簇 KO ✅——重评时确认其余两条件：
    第三模型接入/TENSE 垂直分量机制）；
  - qwen 全词表补采（可选降级）；F_cls qwen 列扩展（P4240 顺延）。

### ⑥ 下轮建议（2026-12-15 10:15 更新）
- 清账进度：T10 ✅ CR、T4 ✅ CR、T14 ✅ 加强（维持）、T6 ✅ 加强精化（维持）、
  T7 ✅ **CLOSED**（P4254）；PARTIAL 10→6（T8/T15/T9/T3/D5/T13/T1 中余 6 条）。
- **下一主线 = 继续清账序**：
  1. T8 qwen/gemma 因果链移植（GPU ~2h）。
  2. T15 词法剥离重测（~2h）；T9 gemma 留出族（中）。
- **P4253 新靶（可并行插入）**：#7722 定位（KO 归因+权重剖面 ~30min）；
  7361↔H14 通路干预。**P4254 新靶**：qwen T2 句式实体特异消失机制
  （模板条件化 ~30min）。
- 层级线已闭环；P4252 图谱第二遍候选=历史族补进图谱+树度性 null 校准版。
- (b) 低秩子空间重置协议：排在清账序后。

### 已完成（近两轮）
- ① svd1 失败机理 ✅ P4231；② glm 阈值层定位 ✅ P4232；③ qwen k=3/5 补点 ✅ P4233；
  ④ P4227 双峰异质标注 ✅ P4234；理论 v3.24 ✅ P4235；层带补证 ✅ P4236；
  Q1 键侧参数级 ✅ P4237。

## 5. 速查表（近期轮次索引；详情回 MEMO）

- **P4253** T6 补偿级联收口（GPU 6.5min，判决 `T6_PARTIAL_STRENGTHENED`）：
  core4 协议 15 臂+4 capture，COMP4=[7361,13637,11864,722]（P3985 梯度 top_comp
  排除 GAIN3；PREREG 显式区分 P3983 旧 OPEN5）。G-A 全过（ga0=0，跨进程 dev
  max 0.0158，FC5P3 复刻 2.5472 vs 2.5560）。**G-C1 过**：COMP4 钳回升罚
  0.8075=MLP 补偿高度集中；**G-C2/C3 败**：FGAIN 后 COMP4 钳回仍升罚
  0.2033=级联二分（attention 100% 下游复现 δ=0.004，MLP 75% 下游+25% 独立
  →宽带偏离[capture：#7722/62/1799 残余]）；**G-C4**：joint 0.8244<加性和
  1.0066=双域冗余 −0.18；**G-C5**：7361 单元独占 64%=MLP 域内点状（分布式
  证伪）。补偿移除反噬：#4131 偏离 947→1014（+7%）。新靶=#7722+7361↔H14。
  编号勘误：执行误用 4252（未走 next）被行业线占用→改号 4253；**教训=执行
  相必须先 next 取号再写 PREREG**。产物：tests/glm5/result/p4253_t6_cascade/
- **P4252** CLASS_ATLAS_MAP[行业线]（零 GPU，判决 `ATLAS_SHARED_EUCLIDEAN`
  [glm]/qwen MIXED）：P4246 冻结全场 18 节点角度几何图谱。跨模型 Mantel
  ρ=0.824（p=0.0005）=**第三个跨模型不变量级结果**（继质心轴充分性 8/8、
  对齐剖面 REPLICATED）；角度近邻=语义近邻、抽象域几何孤立（近正交）；
  有效维度 5-7；树度性带读 EUCLIDEAN/MIXED 但 null p=1.0（双记：强结构化
  连续度量，非精确树/欧氏）。教训：spearman-with-ties 枚举顺序须钉死
  （P45.spearman 并列不取平均，顺序偏移 0.012）。
- **P4246** HIER_STRIP（GPU 10.1min，判决 `HIERSTRIP_INDEPENDENT_ENCODING_NESTED_
  DISTANCE_MONOTONE`[glm]/`..._MIXED_...`[qwen]）：锚词（东西/事物）最小对剥离
  「是一种」陈述共项后重测层级三问。**Q3 翻案**：净轴 |cos| vs 树距离单调
  （ρ=−0.231 p=0.002 / −0.233 p=0.0015，dom-owncls 0.790/0.862>foreigncls
  0.496/0.660；samedom 0.775/0.927>crossdom 0.597/0.830）——P4245 判负=陈述
  共项伪影，**语义树距离经轴间角度编码为真**。Q1 净压缩律 0/5 双重判负定案
  （null 紧贴 V）。Q2 qwen 原嵌套=共项伪影（5/5→2/5），glm 4/5。G-A1 跨进程
  轴级复现 min|cos|=1.000000（点级 bf16 漂移轴级全平均）。次级：净轴 PC1 仍
  0.677/0.862（第二共项=类轴家族方向，Q3 单调的载体）。方法学：帧共项剥离
  应成跨类轴谱相位默认协议；强投影相关可由共享分量单独制造。产物：
  states npz×2（636 句全层 f32）+report_main.json。
- **P4245** HIERARCHY_COMPRESSION 执行（GPU 7.3min，判决 `HIER_INDEPENDENT_ENCODING_
  MIXED_NO_MONOTONICITY_REUSE`[glm]/`..._NESTED_...`[qwen]）：5 域×13 类×8 实体=
  104 实体中文陈述帧，末列 L39 态。Q1 压缩律 0/5 双模型判负（V 全低于域内置换
  null95）但机制=类轴 PC1 占 90.0%/98.3%（类轴互 cos med 0.93-0.99 近共线）；
  Q2 qwen NESTED 5/5（ρ 0.93-0.99）/glm MIXED 3/5；Q3 角度谱判负（轴类型主导非
  树距离，组内方向正确 dom-owncls>dom-foreigncls）；Q4a phys 分立过/abstract 败；
  Q4b glm 过 qwen 差 0.005 边缘。诊断（次级）：去 PC1 后 dom-owncls 残差 cos=
  foreigncls 的 2.6-2.9×=从属残差编码真实。装置：G-M1 v1.1（单 token 放宽为
  decode 回读断言，多字轴词保留）、G-A0 dev=0、null=域内置换 400/距离 2000。
  产物：states_{glm,qwen}.npz（全层末列 f32）+diagnostic_pc1_residual.json。
- **P4244** THEORY_COMPOSITION_v3.26 落盘（现役）：γ 条件化平面（连续谱×条件化，
  补偿状态=运行时状态）+qwen 枢纽格局与跨模型簇级否定（几何枢纽≠因果枢纽，写入链
  三点同构）+八环干预链两处改述（γ(model,conditioning)；候选带/承载解耦）+方法学
  六条（采集→写盘→判决→再写盘/双值锚/跨进程小分母/NAT 勿放族循环/先落盘兑现/
  自适应分支双锚）。
- **P4243** THEORY_PAPER_v4 落盘：`previews/paper_intelligence_theory_v4.md`（合并
  版论文，v3.10 基底+v3.11-v3.25 增量+P4239/4240/4242；十二项增量声明；零 GPU 非
  新主张）。
- **P4242** HIERARCHY_COMPRESSION 立项：层级/域级几何四问（Q1 压缩律/Q2 嵌套/
  Q3 角度谱/Q4 抽象分立）；三级层级材料（5 域×2-3 类×6-8 实体，100-150 实体）；
  判负预案（Q1 负→INDEPENDENT_ENCODING；Q3 负→转查子空间谱）；用户已批优先。
- **P4241** QWEN_CLUSTER_KO（GPU 1h24m，判决 `CLUSTER_KO_PARTIAL`）：29 候选簇级
  KO 全 partial（FULL max F_evt 0.275>F_syn_n 0.152>F_sem 0.103>F_syn_t 0.066，
  writer 门 0.50 零命中；随机全净 max 0.059）；枢纽单 KO ≤0.114/双 KO=F_evt 读出
  部分贡献件（跨进程 0.18~1.7 漂移）；**分布式否定跨模型第三点闭合+几何枢纽≠因果
  枢纽**；PREREG 三版（nat 记账 bug→跨进程小分母脆弱区，撤销单进程 HUB_WRITER）。
- **P4240** QWEN_HEAD_ATLAS_A（GPU 6min，判决 `STAGE_A_Q_HUB`）：qwen 1600 cells×
  4 族（P4131 装置移植，G-A1q 全过 58 词全单 token）；候选 29/1600（F_syn_t 18 带
  L24-38 峰 L27h20 z=6.78≫F_evt 7/F_sem 2/F_syn_n 2）；**R≥2 枢纽 2 个** L31h36
  （7.63+5.08）/L25h15——glm 零 R≥2，分叉树几何层复活信号；单复数带 glm L33h24→
  qwen L35。事故：qwen14 attention 已合并 5120→reshape 恢复 per-head；RES str
  bug report 崩但 npy 先落盘零重跑。

- **P4238** THEORY_COMPOSITION_v3.25 落盘（现役）：层带事件表 v2（L37-39 分散带，同层收敛否定，粗分界强化）+绑定参数级空清单（Q1 交付：三维否定链补齐=头 P4150/层带 P4228/参数 P4237）+干预链第八环（载体对 K/V 内容重写鲁棒、对词位级结构擦除敏感——与编译隐喻「读结构不读值」参数级闭合）+方法学六条（含**装置阳性锚设计**：判负结论须预注册已知强效应对照臂区分「真无效应」与「装置失效」）。

- **P4237** Q1_BINDPARAM_KEYSIDE（GPU 1h34m+8min，判决 `BINDING_DISTRIBUTED_CROSSLAYER`）：
  Q1 正式落地。装置=P5ae 词位级键侧装置参数级化——asked span 的 k_proj（rope 旋转前）/
  v_proj 输出在选定 kv 头 swap 为同 row placebo span（ground 属性词位）对应输出；
  SHUFFLE null（跨行错配+行置换自避免）匹配臂结构。**Stage1 80 臂全不显著**（40 层×
  2 通路，n=64；最大 S1_v24 gold −0.344 vs 其 null −0.312=null 解释；k 通路弱聚
  L8/10/12/21/24/32 −0.125；machinery=True NAT gold 8.594/attn_move 0.03）；Stage2/3
  按预注册取消。**Stage0 装置对照闭环**（PREREG v1.2）：JOINT_EMB 阳性锚逐位复现 P5ae
  （asked span hidden blocks {2,4,6,8} 重置裸嵌入→ratio lift L4 +0.29/L6 **+11.09**/
  L8 +3.99，冻结 0.316/11.55/4.33；gold −3.67）；JOINT_SWAP 全零（ratio −0.07~+0.09、
  gold −0.45）→**绑定不在 K/V 内容坐标**；P5ae 键侧效应=词位级结构擦除（幅度通路）
  非绑定内容；「内容身份 vs 结构存在性」分离的参数级版本。Q1 验收=**空参数地址清单**
  +重置因果账（report_stage0.json）。PREREG 三版：v1→v1.1（**P5ae nat_flip=0.0 是
  材料属性**，flip 判据失效→Δgold_med paired）→v1.2（对照臂）。方法学：**forward
  循环缺 no_grad → Windows 原生 segfault exit 139 无 traceback**；smoke 臂集须在
  构造处截断；分析态 probs 应落盘（Stage1 probs 未存致 ratio 不可回放，Stage0 补
  通道确认）；glm9 GQA=2 kv 头×128 dim；RESIDENT=5.5GB 161 臂 1h34m。
- **P4236** READOUT_REBAND_CORROB（零 GPU，判决 `NO_QWEN_REBAND`）：v3.24「读出
  重整层带」补证=qwen gold sep（vs rand gold，配对差）逐层拐点 6/7 臂=**L39**（仅
  comp_rand_2.0=L37 delta 0.17），非 {37,38}；glm gold 事件=L38（P4232 冻结）——
  **相邻层错位非同层收敛**。G-Q2：glm svd1/3/6 全层无符号翻转无 <50% 弱化（svd1
  4.09→2.82 平滑 31% vs qwen svd1 L37 界面 100% 崩塌反号）——层带形态模型异质。
  v3.24 修正：事件带=L37-39 分散（模型×通道组合决定），「同层收敛」否定；粗分界
  L34-36/L37-39 保留。方法学：gold 判据必须用配对差 sep（rand gold 基线逐层 −6→
  −1.8 非零）；拐点判据 argmax 单层差在 selftest 三形断言。
- **Q1 优先级评估结论（2026-12-15，本轮任务收尾）**：**建议优先开工 Q1（绑定参数级存储定位）**。理由：① T 线刚闭环于自然换线点（七环全图+层带事件表 v3.24），v3.25 候选补证是零 GPU 小任务不阻塞；② Q1 是 AGENTS「单坐标/单神经元/单参数」目标的最后落点、颜色线资产最全（S5/S6 档案零新采集）、成本 <3h GPU；③ 本轮 P4220-4233 建立的干预装置纪律（arm 构造/锚位级化/门常量/PREREG 制度化）恰在最佳状态，向参数级 KO/重置迁移的边际成本最低；④ 若判「分布式存储」与 T 线分布式写入结论同构，仍有理论价值不白做。开工顺序建议：先半天零 GPU 完成②（读出重整层带补证，防上下文衰减），再 Q1 立项。
- **P4235** THEORY_COMPOSITION_v3.24 落盘（现役）：层带事件表（双模型读出事件收敛 L37-38 界面）+输入规格定形（rank≥2 检验位置=L37 界面+平台 k=2..6 峰 k=3）+语言绑定三因子细化+renorm 全层中性+方法学五条。
- **P4234** MATE_XLING_ENTITY_ANNOTATION（零 GPU，判决 `CLASS_STRUCTURED×ENTITY_LEVEL_CONSISTENT`）：P4227 other 剖面跨语言对齐异质标注。G-M1 类结构过（Fisher p_min=0.0084 乐器类）：服装 med +0.659（12/12 正）>家电 +0.339（12/12）>乐器 +0.245（8/4）——**全部 4 负实体在乐器类**（口风琴/电钢琴/羽管键琴=键盘乐器 3 个+尤克里里）；G-M2 跨模型 ρ=0.566 p=3.2e-4=实体属性非模型噪声。强次级：cos~norm_ratio 双模型 0.533/0.747（op_en 相对强度连续预测对齐度）；词面长度全不显著。
- **P4233** QWEN_RANK_DOSE_K35（GPU qwen 22min+glm 8min，判决 `PLATEAU_K2_K6_CONFIRMED_STRUCT_DOSE_DIVERGENT`）：k 曲线（L39@2.0，门 0.78015）k=1 死 +0.707 / k=2 −1.53 / **k=3 −2.21 峰** / k=4 −1.98 / k=5 −2.07 / k=6 −1.96——rank≥2 平台定形非严格单调；@1.0 剂量下 svd3/5 活（−0.99/−1.15）而 comp_rand@1.0 死（+0.23），同剂量对照 −1.26/−1.23（+P4228 svd6 −1.10 三点同向）=完整补空间含干扰成分三次复证。glm 面板（无门登记）：same/rand sep 1.4168/1.3558 精确复现；svd1/3/6 臂大正效应 +1.5~+4.1 与 P4222 comp 系同向，M1a 前提失败不判读。**PREREG v1.1：glm 锚口径勘误**（P4216 时代 raw med 死值 0.8588→现行配对 sep 1.4168/1.3558，门未动非 gate-shopping）。方法学：SVD 臂构造器 tail2 硬依赖 ks 含 2（selftest 捕获）；分支前共用日志行 stale 值误导排查（锚计算已移入分支）。
- **P4232** GLM_THRESHOLD_LAYER_LOCATE（零 GPU，判决 `LATE_DECAY`）：glm α 网格全层展开。负 α 三臂（−1/−0.5/0）半衰层恒=**L38**（比率 0.4/0.5/0.6 稳健），且 L38 浅化后 **L39 回升**（s−0.5: −1.32→−0.53→−1.19）=单层读出重整非渐进衰减；α 曲线形状（谷 α=−0.5/过零窄带）L34 一次成形后逐层保形；gold med 同 L38-39 骤降（读出重加权同事件位）；**renorm 中性全层验证 54 对全过**（P4229 勘误加固）。与 P4231 对照：双模型层带事件均落 L37-38 界面=跨模型收敛读出重整层带（v3.25 候选）。
- **P4231** SVD1_FAIL_MECHANISM（零 GPU，判决 `MID_DEATH`）：svd1 死亡层=**L37**（曲线 −1.95→−2.32→−1.53→**−0.06**→+0.08→+0.71；门 ±0.1 稳健）；svd2/4/6 全层存活、tail2/comp_rand@2 死于 L38。**最强观察：svd1~svd2 态余弦全层 0.971-0.979 但行为分离 L36→L37 完全分叉**——Vt[1] 在态空间占比极小却被 L37 读出级放大为必需件=「rank≥2 规格」是读出投影级判据非态范数级；L35 为所有活臂共同放大峰；svd1 死亡非弱剂量伪影（vs comp_rand@1.0 对照 L37/L38 反向）。方法学：**max6_of 须逐实体掩码**（全局列排除在本批 3/7 类覆盖下泄漏 gold 列，dev 8.28 伪复现被 selftest 全路径锚捕获）；P4228 profiles.npz 全层落盘使层定位零 GPU 完成。
- **P4230** THEORY_COMPOSITION_v3.23 落盘：双通路×非线性编码表+七环干预链全图+编译隐喻定形+renorm 勘误+方法学六条。
- **P4229** GLM_DOSE_GRID（glm GPU 11min48s，判决 `SATURATED`）：α 网格（other 坐标←α·c_other，gold+补空间不动）+renorm A/B。**L34 响应=阈值式非线性**（α=+1:+1.42→+0.5:−0.18→0:−1.33→−0.5:−1.81 谷→−1:−1.25 非单调；过零 L34 +0.555/L39 +0.326；L39 中间臂 ns 衰减）；**renorm A/B 全零效应**（|med|≤0.002 p 0.33-0.91）→P4225 |s−1| 相关判混杂（复测符号翻转 −0.444 p=0.0067）；other 仅占 glm op 范数 5.2%。锚 G-A1 dev 0.0/0.0、G-A2 dev 1.0e-05。方法学：α=+1 renorm≡same 恒等闭合网格；noren 臂补空间逐字不动=A/B 构造级干净；selftest 捕获 sub(6维) 传参 2 处。
- **P4228** COMP_RANK_DOSE（qwen GPU 29min46s，判决 `TOPK_CARRIER`）：补空间替换为总体 SVD top-k 重构 vs 尾部。**svd2/4/6 全存活且强于 same**（配对 med −1.525 p=0.0067/−1.979/−1.960 vs same −1.5603）；svd1 死（+0.707 反号；L34 −1.953 活=即时响应可、传播不可）；tail2 死（−0.684 门下缘）；comp_rand 锚复现 P4222（−0.399）；剂量一致（svd6@1 vs comp_rand@1 −1.102 p=1.1e-5）。k 单调性=平台非严格（0.71→1.52→1.98→1.96）。与 P4224 和解：相关性判负测「强度线性」、干预 PASS 测「结构充分」两问题分离。构造锚位级化：comp_rand 经 P4222 build_vectors 原样生成→G-A2 dev=0.0。方法学：rank≤实体数时 Vt[k:] 空须守卫（selftest 捕获）；前台长 GPU 任务被 SIGTERM 截断丢 npz→一律后台。

- **P4227** MATE_STRUCT_XLING（qwen GPU 21min+glm GPU 8min，判决 `qwen=NOT_UNIVERSAL`/`glm=STRUCT_UNIVERSAL_BEHAVIOR_DIVERGENT`）：英文构造 op_en 注入中文 cloze。gold 坐标跨语言一致（ρ≈0.6）；other 剖面部分对齐（glm 0.372 p=1.6e-05 / qwen 0.318 p=0.012 边缘）；**行为双模型不复现**（qwen ratio 0.32+L34 反号 en +1.42 vs zh −2.17；glm L39 反号 −0.41 vs +1.36）——互换行为=表面语言纠缠结构。锚 G-A1 双模型 diff=0.0 位级（zh 块独立 batching）。方法学：同语言句块独立 batching（bf16 batch 组成敏感新变体）/analyze 分模型存 report/argparse 显式声明全部参数。
- **P4226** THEORY_COMPOSITION_v3.22 落盘（现役）：层带解耦定量形态+P4225 混杂结构并入+干预端总图 renorm 行+方法学五条（次级线索禁升级/偏相关退化防护/判据选择入 PREREG/renorm 非中性/宽矩阵随机基）。
- **P4225** GLM_FLIP_GEOM_MOD（零 GPU，判决 `CONFOUND_EXPLAINED`+实体级锚确证）：P4224 glm 线索判负为混杂（偏 ρ=0.272、x_1~‖op‖ −0.89、随机基 z=0.33）；**反转幅度由行坐标内容幅度 a 主导**（ρ(swing,a)=0.669 p=8.1e-6）；**renorm 偏差强预测子**（0.571 p=2.8e-4，P4222 glm 臂限定条件）；flip=部分反转非镜像（G-L FAIL −0.44）。方法学：偏 Spearman 退化防护（共线控制 lstsq 残差=机器噪声绕过 std==0，selftest 捕获）。
- **P4224** COMP_SUBSPACE_LOCATE（零 GPU，判决 `NO_LINEAR_CARRIER`+层带解耦）：L39 再生在补空间内不可线性定位（top SVD ρ=0.201=随机基水平 z=−0.13、gold_swap 0.204）；**轨迹解耦 ρ: L34 0.49→L36 0.53→L39 0.20 单调衰减**=再生逐步脱离种子几何；G-S3 杀死+对齐解离复现。方法学：宽矩阵随机基=投影后 SVD 的 Vt；端点判据 vs 轨迹判据选择须入 PREREG。
- **P4223** THEORY_COMPOSITION_v3.21 落盘（现役）：载体双分离定形[中心结构表+干预链总图更新+干预端双杠杆记分]+方法学四条。
- **P4222** COMPLEMENT_INTERVENTION（qwen GPU 20min+glm GPU 9.5min，判决 `qwen=REST_CARRIER_COMPLEMENT`/`glm=INVALID_INTERVENTION`）：保持 other 坐标不动拆分双载体——**qwen 三门对齐：补空间=再生载体**（comp_rand L39 −0.40/comp_only −0.69 过门 0.78015、gold_swap −1.45 保持、@1.0 +0.23 剂量一致；gold 坐标排除）；**glm 双分离：comp 系显著持续 +1.31~+1.56（补空间非载体）、mod_flip L34 −1.25 反转（行坐标承载）**——「主动再生」机制模型特异。锚 G-A1 双模型位级复现（4.4e-16/5e-8）。glm live capture 机器首次跑通。glm 判 INVALID 系 M1a 前提失败[glm L34 gold 投影不受 gold 坐标控制=诊断发现]。
- **P4221** THEORY_COMPOSITION_v3.20 落盘：干预端第 6 环判负并入+L39 分离「中段主动再生」新定形+种子语义精化（全几何携载再生指令）。
- **P4220** OTHER_COMPONENT_INTERVENTION（qwen GPU 27min，判决 `INVALID_INTERVENTION`）：改造注入向量 other 坐标（mod_rand/mod_zero/mod_flip，gold+补空间不动，renorm 到原范数；other 仅占 op 范数 3.25%）。G-M1 FAIL（mod_rand L34 −1.18 仅走 54%）、G-B1 FAIL、G-B2 PASS、G-B3 FAIL；**L39 全臂再生**（flip L34 −0.09 清除→L39 −2.17 完全再生强于 same −1.56）→L39 分离=中段从 gold+补空间（96.7% 范数）主动再生。gold 通道全层保持（操纵特异性成立）。PREREG v1.1 门口径勘误（配对差≠中位数差，第三次；判决方向不敏感）。
- **P4218-P4219**：other 分量层带起源 MIDBAND_ACCUMULATION（glm 零 GPU+qwen GPU 27min，L34 诞生 glm +1.42/qwen −2.17 符号相反；传播 fate 分歧；L39 存活与 P4216 精确衔接）+理论 v3.19（五环闭合）。qwen_states_layers.npz 首次逐层态落盘。
- **P4212-P4217**：cand 挤度否证（INSUFFICIENT_GEOM）→qwen 排序签名（RANK_SELECTIVITY_ABSENT_OR_DIVERGENT）→行范数+delta 占比否证（GEOM_NORM_BOTH_EXCLUDED）→理论 v3.17→**P4216 DR_PROJ_SWAP=STATE_SIDE_PROJECTION_SWAP（互换定位重大修正：Δr 投影反向成立，径向占比仅 16-22%）**→理论 v3.18。
- **P4210-P4211**：SWAP_LOCUS（初判 READOUT_SIDE_MODEL_SPECIFIC，后经 P4216 修正为态侧投影）+理论 v3.16。
- 挂起项：P3998（SAELens 6.x+gemma-3-4b）、63 臂 qwen 闭环、qwen 簇级 KO、qwen 全词表补采（可选降级）、4119 撞号择期、P6p 反向、复合律零命中、LEDGER 死链、MASTER_TABLE@p3968_s6。

## 6. 易犯错误清单（最新在前）

- **先落盘原始结果再跑 verdict**（P4239 事故）：verdict/后处理崩溃时整个 GPU 采集丢失
  （35min 重跑）——main 结构应为「采集→写盘→判决→再写盘」，判决异常不损数据。
- **后台任务输出重定向到文件时 TaskOutput 恒空**：进度一律查日志文件，勿反复 block 轮询。
- **max6_of 须逐实体 gold 掩码**（P4231）：全局列排除在实体类覆盖不满 PARENTS 时（本批 3/7 类）把部分实体的 gold 列混入 max6，产生 dev 8.28/corr 0.949 的伪复现——复用冻结分析器函数原样（p2.max6_of），禁语义近似重写。
- **SVD 臂构造器的 tail2 臂硬依赖 ks 含 k=2**（P4233 selftest）：P4228 冻结 ks 恰含 2 掩盖隐患；外部调用传任意 ks 须补 2 后丢弃多余臂，或先审源码约束。

- **前台长 GPU 任务会被 SIGTERM 截断**（P4228）：npz 未保存即丢，一律 run_in_background+日志文件推进监控。
- **SVD rank 泄漏检查守卫**（P4228 selftest）：rank≤实体数时 Vt[k:] 可为空，零尺寸 reduce 崩。
- **other 部分投影前须嵌入全坐标维**（P4229 selftest 捕获 2 处）：c[om] 是 6 维，直接 sub() 崩——先嵌入 7 维 full 向量再 U.T@ 投影。
- **open('w') 先截断后校验**（P4224 事故）：`open(p,'w',newline=...)` 参数非法时文件已被清空——写入前先构造完整内容变量，用单次 Write/Edit；HEREDOC 内嵌 Python 时转义易错，改用工具。
- **偏 Spearman 须加相对尺度退化防护**（P4225 selftest）：完全共线控制变量 lstsq 残差=机器噪声（1e-13），绕过 std==0 检查给出伪相关；防护 std(resid)<1e-8·std(rank)。
- **次级面板强相关禁升级主结论**（P4224→P4225 教训链）：混杂控制前 ρ=0.664 只登记线索；G-F1 偏相关设计即执行该纪律。
- **renorm 后 s 禁从范数反推**（P4222 selftest）：重归一使 ‖v_mod‖=‖v_orig‖→反推恒=1；s 须构造显式传递（s_arrs 落盘）；多臂参照对照表逐臂核对。
- **配对差 med ≠ 中位数差**（P4220，第三次同类教训）：门常量从权威冻结表（report_main.json separation_table）取，禁从 npz 中位数手工重算。
- **capture 态一律 float32**（P4218）：float16 量化污染投影统计。
- **round 落盘容差按存储精度分档**：float16 lg→0.02；float32 GPU→6e-4；round3−round3→1.5e-3；round4→5e-5。
- **row_ix 行映射**：冻结态 npz 全表序 vs smoke 子集须显式映射（36/252/smoke 三分支）。
- **宽矩阵随机基**：行空间正交基用投影后 SVD 的 Vt；np.linalg.qr 对宽矩阵返回 Q(m×m)，行向量维度错误。
- **f-string 跨行语法错**（两次）：长表达式先赋值再插值。
- **smoke 不预示判决**（三演证明）：smoke 只验机器；纯离线分析相位 smoke≈main 属预期。
- 迭代排斥投影公式禁标量广播；numpy bool 进 JSON 前 bool()；McNemar/wilcoxon 全零差显式 p=1.0；后台任务禁 shell `&`；脚本路径禁 getcwd 锚定；恢复率一律 P4143 位移口径。
