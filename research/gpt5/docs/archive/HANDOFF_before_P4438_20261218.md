# HANDOFF — GLM5 可解释性研究交接（2026-12-17 01:56）

> 面向下一个接手的 agent。读完全文即可继续工作，无需回溯历史对话。
> 注：本文件曾于 2026-12-14 22:15 因 `open('w')` 先截断后校验的事故被清空后重建；权威记录 `research/glm5/docs/AGI_GLM5_MEMO.md` 未受影响。

## 0. 一句话现状

**max_phase=4427（12-18 凌晨复核回应链：P4421 独立复核[外部]三硬伤全部代码核实成立→P4422 理论勘误 v3.62[a][律 2 降 v3.20：⑩ 撤回候选定理级[corr 1.0000=读出构造性+「参数级」实为激活级]、⑪ 口径重标定[8.9%=二阶残差/纯加性残差 30.1%]、P4417 注入层级与 G-SPEC 构造性勘误、四条方法增量]→P4425 PINT_GEN_EC_FIRST[交互行形状强跨实体共享[对齐 0.37-0.40 vs 零假设 q999≈0.02-0.04]但 ec≥ep，「ep>ec 结构属性优先」排序反转；两连方法教训=正交分解零和性使均值/标量迁移定义性退化→子空间对齐+circular-shift 零假设；绑定方向库 binding_lib.npz 落盘]→P4426 SBEDIT_BIAS_LIKE_EDIT_PASS_RAND_CLEAN[写瓤保皮首回合：部分条件化方向 4× 翻目标 70.6% 但破坏保护 35.3%[G-PROTECT FAIL]，机制无关 logit 偏置双满分→**线性方向族内选择性寻址不支持**，条件化路由/非线性寻址登记 v2]→P4427 FAMV_SECOND_ORDER_GENERALIZES_LOWRANK_EFFICIENT[90 块留 (e,p,c) LS 留出：二阶模型对未见组合误差比加性低 44.8%[硬伤一「未见组合验证」闭合]，实体涉及交互表 rank-1 重构零损失=B_ij 低秩双线性充分]）；**P4419 width4096/P4420 k32 仍排队等用户授权；P4418 中止保留；GPU 空闲基线，无在途任务。现役理论 v3.62[a]。**
本轮（12-17 17:44）P4415（**`SLOTINJ_DOSE_PASS_SPEC_PARTIAL_ADDITIVE_RND_HIGH`**：GPU 2.0min——P4413 冻结原始态[sha 0faed5d4]重算 s/p/c 等级对比轴[level0−level1: 新鲜的−熟透的/皮−瓤/红−黄，PREREG v1.1 注记规避 PC1 符号任意]，L21 注入→19 层非线性→L39 读出[**同义反复守卫：L39 注入+线性读出=构造恒等禁用**]；G-DOSE PASS 3/3 严格单调近线性[s 2.02→4.09→8.25/γ 翻倍响应翻倍，无饱和=P4149 呼应]；G-SPEC PARTIAL 1/3：部分轴高度特异[p→s 0.19/p→c 0.07<7% 自身]，**状态×色交叉污染 s→c −2.20/c→s −2.89[负号=对消方向，槽系第一对非独立轴候选，与 P4413 色=耦合枢纽候选呼应]**；G-ADD ADDITIVE 0.0383<0.15=**槽加性域因果确认**[叠加扰动跨 19 层保持加性；P4413 观察 8.9%+P4411 接口=三角闭合]；G-RND HIGH med 0.773>10%×3.01[诚实解读=随机投影噪声量级~‖v‖/√W=own 17-25%，门偏严登记不构成实质威胁]；载体=36 留出实体句[葡萄/柠檬/梨/菠萝/芒果/枣×皮/瓤/核×红/绿]；v1.2 注记=PREREG 材料矛盾[3 色 vs 36 句]以 36 为准；selftest 5 项[st1 修正=anova_layer 只含主效应+两两交互，3/4 阶进残差，H−pred≡res 恒等；gate_spec 交叉数据源 bug 修复=交叉响应须取 cross_detail 非 med_drho]）。
本轮（12-17 17:34）P4414（**`THEORY_COMPOSITION_v3.61`**：previews/THEORY_COMPOSITION_v3.61.md，律 2 升 v3.19——**⑩ 写入接口=轴方向**[P4411 候选定理级：min-L1 神经元实现≡轴注入 corr 1.0000，P4150/4156/4157/4158/4411 完整链，范围限定 L39×glm×类轴差]；**⑪ 槽加性域**[P4413，残差 8.9%+最大交互 7.4%，材料域限定]；**属性轴谱系登记**[类轴 P4246→属性轴[颜色 23× 因果可写]→槽轴三层共存、可分离、组合加性=「条件化齿轮组」齿轮间隙图谱第一版]；跨模型两极+Q3 普适强制两栏纪律[机制不变量 vs 模型属性]；SAE C 段登记工程链状态[假说 A 复训检验已授权]。方法规范增量：判决路径全链路 selftest+键名单一常量派生[ps/sp 事故]/先落盘再判决三生效+重放=合法复算/后台启动 cd+绝对路径铁律/dtype 转换纪律）。
本轮（12-17 12:56）P4413（**`PSLOT_PART_HIT_STATE_HIT_BIND_ENTITY_PART_EDIT_ADDITIVE`**：270 网格四因素 ANOVA+六对置换——四门全过：G_PART HIT[部分主效应 0.1235≥0.03]、G_STATE HIT[状态 0.2220+state×color 置换显著，等长 3 字子网格 0.0742 仍显著=非长度混杂]、G_BIND ENTITY_PART[实体×部分 0.0320>实体×色 0.0279=结构属性优先绑定]、G_EDIT ADDITIVE[残差 0.0885<0.15，最大交互仅 7.4%]→**组合语义在 L39 写入域线性叠加为主**[实体轴+属性槽轴叠加+弱交互]，与 P4411 轴接口结论互证；部分×状态弱耦合置换显著[0.0231, E_obs 3.34e4>q999 3026]；事故三起均先落盘救回[batch_prep 8 倍数 bug v1.1 修复/采集后进程硬杀→npz 完整重放/判决路径 ps→sp 键名 v1.2 勘误]；诚实边界=材料域+L39 读出位+状态词时体未分离）。
本轮（12-17 12:45）P4412（**`COLOR_AXIS_MODERATE_ORDER_HIT_INJECT_HIT_COORD_SEPARATE`**：GPU 21.1min[200 置换批前向占 20min]——四门全过：G-DIM AXIS_MODERATE[frac_color 0.1302/n90=5/PR 3.41 居中带]、G-ORDER ORDER_HIT[|rho| 0.410>q999 0.345，13 实体逐实体 rho 全正 0.03-0.77 中位 0.43]、G-INJECT HIT[典型色方向注入 d=3.142 vs 等范数形状/尺寸对照 0.136=**23.0×** 特异，p=0.005]、H4 COORD_SEPARATE[top-3 颜色轴 vs 13 冻结类轴 max|cos| 0.271<0.7 但>null_q95 0.041=结构化独立]→**颜色=自足属性坐标系**[n90=5×谱序跨实体一致×因果可写×与类轴族分离]，首个与 P4246 类轴同协议闭环的非类属性轴；v1.1 dtype 勘误[float32→bf16 lm_head]；size 网格 13×2 笔误登记；谨慎=词形差异混杂/单模型单层/谱序逐实体异质 0.03-0.77）。
本轮（12-17 12:20）P4411（**`EDIT_DENSE_FLIP_PASS_SPEC_FAIL_INTERFACE_TIE`**：GPU 8.2min——min-L1 逆问题[Δh=μ_动物−μ_水果，FISTA 自写]三档 ε 无稀疏角[active 4302/4022/3750=全 DENSE]；FLIP_PASS[target 0.481/holdout 0.357]；SPEC_FAIL 但探针边际=跨句恒定加性位移[−50→+3 均匀平移]=轴边际全局坐标证据非破坏；**INTERFACE TIE d=0.000：min-L1 神经元实现≡质心轴注入行为恒等[corr 1.0000, 方向一致 1.0]**→L39 写入接口=轴方向本身，参数级齿轮独立接口干净否定；v1.1 勘误=名称修复+savez 提前判决前[首跑崩溃丢采集]；IN 臂 gate 非线性混杂登记；锚一阶 rel=0.0008）。
本轮（12-17 12:00）P4410（**`HIERSTRIP_COMPRESSIBLE_FLAT_DISTANCE_MONOTONE`**：GPU 轻 51s——gemma3-4b L33 层级压缩三问[P4246 薄适配，G-A0 双采集逐位 dev=0 锚]：Q1s 4/5 COMPRESSIBLE[抽象概念败 v=0.0011]、Q2s 1/5 FLAT[仅动物]、Q3s DISTANCE_MONOTONE rho=−0.277 p=0.0015 n=153；**跨模型两极结构**：glm/qwen=INDEPENDENT_ENCODING×NESTED/MIXED×高 pc1_ev[0.677/0.862] vs gemma=COMPRESSIBLE×FLAT×pc1_ev 0.168；Q3s=三模型普适不变量第三次复制[|rho| 0.23-0.28]；可压缩≠可读性张力登记）。
本轮（12-17 11:58）P4409（**`SAE_C_SEGMENTS_RECON_FAIL`**：GPU 9h39m——C1[qwen3-4b bf16 36L/2560H, k=32, 16000 步 32.78M tok] recon 0.8030<0.85 FAIL / dead 5.38%✅ / L0=64✅ / readout✅；C2[Qwen3-14B nf4 40L/5120H, k=64, 12000 步 24.59M tok] recon 0.6113<0.75 FAIL / dead 3.66%✅；**跨段对照=14B 比 4b 更差→排除 4b 特异，指向规格级原因**；候选归因 A=token 预算不足[32.8M/24.6M 对 8192 宽字典，C2 loss 末段仍降+readout 表层 token 模式]＞B=nf4 激活噪声[var 811.8=4b 的 3.1 倍，未分离]＞C=decoder 列冗余[C1 证据弱]；D 段 gemma 0.8810 过门→装置可达标，失败集中「更大模型×更低预算」象限；SAE 特征接入实验推迟至字典复训合格）。
本轮（12-17 01:55）P4408（**`SAE_D_PIPELINE_VALID`**：GPU 中量 42m48s——P4318 D→C 链 D 段验收：自写 TopK 装置[非 SAELens]于窄域语料[110082 文本 12.5MB chars，诚实边界=管线验证非正式字典]；G-RECON 0.8810/G-DEAD 0.0569/G-L0 32.0 全过；v1.1 判决前勘误[readout=维度索引占位非 token id/checkpoint 两点]——判决前审查（训练中零 GPU 复核评估口径）纳入流程；v1.2 判决后勘误[EVAL_ROWS 4096/sha 对应声明 report=3633fe93 v1 原文]；C 段[qwen3-14b/4b 正式字典]需 50-200M 语料采集+特征→token 解码补全，proposed 待授权）。
本轮（12-17 01:04）P4407（理论 v3.60：previews/THEORY_COMPOSITION_v3.60.md——⑧‴++ 剂量边界+豁免双层+⑨ rand 链总闭合[方向随机身份×句交互结构化]；分层混合家族四例；方法增量四条[同口径纪律/饱和禁用/判决表优先/守卫前置]）。
本轮（12-17 00:42）P4403（**`EXEMPTION_INTERACTION_PROTECT`**：零 GPU——豁免双层结构：一般 dc2 行加法反事实二分类效度 0.8974/复合器 Spearman −0.8279 显著优于纯 mep −0.6552（Δρ=−0.173）；ks1 层加法规则失效[comp>0 仅 0.346 而实际 100% 幸存]+e_1>0 全 1.0+e med [5.73,9.31,0.45]=交互抬升专注幸存端点；v1.1 复合器口径勘误[deltanet→fullnet 统一]；与 G-ADD-FAIL 兼容=补偿存在且 argmax 大体不变）。
上一轮（12-17 00:38）P4402（**`VACUUM_WINDOW_BOUND_1_2`**：零 GPU 四点复算——互毁份额 γ∈{1,2,4,8} 全 1.0=机制不变量；ks2 层 step1 逃逸率 g1 0.1923<g2 1.0=窗口下边界 γ∈(1,2) 指示层（同向端点抗性）；dc2 分层逃逸 γ=4 峰 0.1731>g8 0.1282+dc0 单调降 0.2372→0.1250=聚合 g8 回落为双构成熄灭非机制失效；分层先行纪律[聚合 γ=4 峰构成伪影精化]）。
本轮（12-17 00:33）P4400（**`REPLICATION_ABSENT_MODEL_SPECIFIC`**：零 GPU——gemma sumM 统一逃逸口径[am∉{端点,dc}] g8 0/624、g4 0/624[非端点 4 行全落 dc=2 内容赢行]；pushM_g8 全步端点率 1.0；双模型对称锚 pushP@dc==EP 行端点率全 1.0=qwen/gemma 共通；v1.1 锚口径勘误[A2 拆 A2a 非端点==4/A2b 统一逃逸==0]；逃逸双 regime+竞争窗口=qwen 特异，机制归因开放）。
上一轮（12-17 00:30）P4399（**`DOSE_THRESHOLD_LOWER_BOUND`**：GPU 极小 g1 四臂 ~12s——dc0 内容赢率四点单调 0.7115(g1)>0.6635(g2)>0.5865(g4)>0.3750(g8)=阈值下界<γ=1[描述性定位非真实阈值主张]；聚合逃逸 g1 0.3013<g2 0.3349<g4 0.3686 峰>g8 0.2532 谷形确认；pushM 端点率四点单调 0.6987<0.8526<0.9712<1.0 γ=1 深降=方向写入效率低剂量侧加速衰减；A1 冻结复算 11 键 dev max 4.6e-5 贴边过 5e-5）。
上一轮（12-17 00:28）P4398（**`TEAR_VACUUM_COLLAPSE`**：零 GPU——dc2 撕裂行几何机制化：push Δ_2=−19.0 压死类 2、delta Δ_1=−12.2 压死类 1 互毁，类 0 Δs_0 中位 +0.44 旁观者相对胜出（定向预测 −5.50 被交互抬升补偿）；G-OPPOSE 1.0/G-ADD-FAIL 0.915/G-KS-STRAT {0.923,0.0,0.885} ks1 豁免/G-CTRL-SAME 0/78 四门全过；step2 ks 层衰减 {0.808,0.077,0.346}；**同义反复守卫**[端点压制净额≤−基线领先=argmax 代数重述弃用]；「撕裂」=真空塌缩非垂直分量非吸引子）。
本轮（12-17 00:20）P4396（**`TAU_DESCRIPTIVE_TIE`**：零 GPU——τ=4 分割=描述性便利分割：5-fold CV LL 阶跃 −87.54 vs 连续 logistic −88.08 差 0.54<门 5、AIC 差 0.04、τ* 跨 5 折恒定但预测等价、Spearman 0.4189 CI[0.314,0.510]——禁「阈值机制」引用，⑦‴措辞收紧）。
上一轮（12-17 00:14）P4395（**`ESCAPE_DOSE_NONMONO`**：GPU 极小 g2 采集 ~12s——剂量面补全：dc0 内容赢率剂量单调 0.3750(g8)<0.5865(g4)<0.6635(g2)；聚合类 0 逃逸率非单调 g4 峰 0.3686=dc 构成混杂（双 regime 漂移）；keep-ks 递增 0.41<0.47<0.48；pushM 端点 g2 失守 0.8526；γ=4=竞争窗口/γ=2=基线保持区；PREREG v1.1 dc 口径勘误连带 P4394）。
上一轮（12-17 00:22 勘误定案）P4394（**`ESCAPE_REGIMESHIFT_THRESH` v1.2**：零 GPU——类 0 逃逸=双 regime：早步 dc2 反向撕裂（dc2 内容拉力指向类 2 与方向端点类 1 相斥，step1 逃逸行 dc2 份额 1.000）→晚步 dc0 内容赢（step4 份额 0.975、内容赢 0.750）；dc2 行内 mep 阈控 7.4×；pushM g8 dc0 行 0/208=非静态吸引子；类质心-轴 1 cos 0.852=基线读数结构非吸引子证据。**判决史：v1.0 ESCAPE_CONTENTWIN_MEPTHRESH 作废[dc=ks[wrong] 口径误用]→v1.1 MIXED_PARTIAL[门失配]→v1.2 定案[kd[wrong] 重标定]**；P4391 官方脚本口径正确未受影响）。
本轮（12-16 23:59）P4393（**`THEORY COMPOSITION v3.57`**：律 2 升 v3.17——⑦‴+份额漂移因果化[基线边际阈控]；⑧‴+共现竞争精化[agree 共存/conflict 构成主导/第三态逃逸限定]；核心图景三层扩四问[写什么/推哪边/落谁家/独占还是分层——强吸引子均匀独占 vs 弱吸引子类分层+阈控漂移两极定案]；Oaxaca 三项分解入册）。
上一轮（12-16 23:58）P4392（**`DIRDOM_UNIFORM_NO_STRATIFY gemma`**：零 GPU——gemma sum 臂逐 ks dirwin 极差 0.014/0（对照 qwen 类分层 0.87-0.95）=方向独占无类分层混合；agree 行 conwin=1.0；g4 内容逃逸登记=仅 pushP 侧 dc2 行 0.173 剂量依赖）。
上一轮（12-16 23:56）P4391（**`CONTEST_PARTIAL qwen`**：零 GPU——sumP/sumM 反差通道定位：Oaxaca 分解 Δ=0.069=成分项 +0.170+非共有行 −0.114+率差项仅 +0.0096（13.9%≤25% 门）；agree 行 dirwin=1.0 全步全臂；G-CONFLICT-BINARY 败=sumM step1 36% 第三态逃逸（真实结构，二选一叙事限定）；PREREG 门 0.95 与标定 0.912 自相矛盾设计失误登记，形式判决维持）。
上一轮（12-16 23:49）P4390（**`FLIPDRIVER_MARGIN_THRESH qwen`**：零 GPU——份额漂移因果化：ep 组内流失 22/30=73%、mep 阈 τ=4 分割 0.957 vs 0.600、流失 med 2.0 vs 保持 5.81、第三类行 0 端点、句级仅 3 翻转——**弱吸引子份额=基线读数×吸引子拉力竞争非句级随机**）。
上一轮（12-16 23:39）P4388（**`WEAKATTR_SHARE_STRUCTURED 双模型`**：零 GPU——弱吸引子份额回归：逐 ks 端点率极差 0.87-0.95 置换 p=0；gemma「稳定混合 0.69」=(1.0+0.05+0.97)/3 精确类分层分解；qwen「漂移」=水果行跨步 0.29→0.04 非句级随机；gemma c_base ρ=−0.342 与 qwen ax2− bmargin ρ=−0.245 过门=残差级调制；**bootstrap 单侧重采事故修正**[CI 与点估计脱钩]）。
上一轮（12-16 23:31）P4387（**`DIRECTION_DOMINATES gemma[g4 稳定]/SIGN_SPLIT qwen[探索性]`**：GPU 极小——共现竞争（「先推后叠」≡ 读出态级加法可交换，改述竞争）：sum 臂 gemma 落点归外加方向 0.9815/1.0、归内容 ≤1.4%（delta_only 0.551→共现塌 0）；qwen 0.55-0.61 vs 0.31-0.39 竞争、内容 delta 稀释方向纯度 1.0→0.80/0.62；范数记账 push/delta 4.4×/2.0×非等设计限定；锚 A1/A2 位级 dev=0 双模型）。
上一轮（12-16 23:25）P4386（**`OFFAXIS_ALLORNONE_AX2HOLD qwen`**：GPU 极小仅 lm_head 提取——off-axis 通道定位：语义距离 ρ=−0.072/token 距离 ρ=−0.008 全败+距离四分位 donor_hit 0.826 vs 0.826 零效应量；轴2 主导行 donor_hit 0.8213≥0.60 过——**内容身份改写是开关不是旋钮**；次级 ρ(sem,|Δc2|)=+0.241 与类对身份异质（ks1_dc0 仅 0.485）登记；锚 A1[P4382 分组全等]/A2/A3 全过；PREREG v1.1 锚容差修订）。
上一轮（12-16 23:11）P4384（**`PRED2_REFUTED 双模型[效应量修正]`**：零 GPU——MI 拆分：A 均匀剂量纯推方向 gemma MI 0.924>qwen 0.762 双高可读；B 行依赖位移方向 gemma MI/H_Y 0.035-0.150 vs qwen 0.418-0.480（7-14 倍反差）——「两种方向是不同对象」定案：gemma 方向可读性专属外加均匀方向、内容携带位移不可读；严格 ≈0 表述废止，引用必须带效应量）。
上一轮（12-16 23:10）P4383（**`DRIFT_AMBIGUOUS qwen/STABLE_MIXED gemma`**：零 GPU——预测①：qwen 轴2 g8 majority [动,动,家,家] 变化 1 次（<2 门）份额 0.40-0.58、g4 变化 2 次达门=漂移性弱吸引子；对照轴0/轴1 份额恒 1.0 完美反差；gemma ax0+=固定混合态 0.69 恒定非漂移）。
上一轮（12-16 23:10）P4382（**`PRED3_FAIL qwen/NOT_ESTIMABLE gemma`**：零 GPU——wrong 臂子轴分层：donor_kd 确定组 0.910 vs 非确定组 0.821 gap 0.089<0.15——**内容身份改写不依赖确定性轴通道**（轴2 上仍 0.82），P4380「轴位移=主要通道」解读再弱化为相关读数；gemma 唯一非确定端点零位移覆盖=NOT_ESTIMABLE 事实登记）。
上一轮（12-16 23:04）P4380（**`MAPPING_WEAK 双模型+确定性子轴限定`**：GPU 每模型 ~12s——均匀剂量 γ=8 纯推臂 3 轴×2 符号端点：qwen 轴0/轴1 纯 ~1.0 但**轴2 0.46/0.57 无确定性吸引子**；gemma 5/6 纯、ax0+ 0.699——「全轴确定性」不成立；补充[exploratory]纯端点受限映射：qwen fullD 可预测 63.8%、命中 0.682、**wrong 臂命中 0.926**[错类 donor 改写主要由轴位移引导]；gemma 可预测 95.9% 但命中≈基线=方向-结果解耦；γ=4 复核臂落盘 raw 可复用）。
上一轮（12-16 23:00）P4379（**`MAPPING_WEAK 双模型`**：零 GPU——换读内容→轴位移中介：自投影臂端点纯度不足[0.577/0.654<0.8]；补充剂量阈值化 qwen map_acc 0.585 vs 基线 0.345[+0.24]/gemma +0.04；off-axis 能量比 0.33/0.60；教训=自投影臂不能当纯轴推臂→催生 P4380）。
上一轮（12-16 23:00）P4378（**`BIMOD_BASE qwen/BIMOD_UNRESOLVED gemma`**：零 GPU——rand 双峰残差三因子分解：F-BASE qwen 过门但非单调[Spearman 0.144 弱证据]；F-NLIN/F-PROTO 败——残差未闭合，新候选=全维基线位形/token 级读出非线性/方向×句交互；锚 coord_acc dev=6.97e-07）。
本轮（12-16 22:50）P4376（**`WEAK_MIXED qwen/NORM_DOMINATED gemma`**：零 GPU——λ² 域「三轴协同 0.26」按 full 臂扰动范数四分位分层：gemma gaps[−0.057→0.181]=**范数伪影撤销协同**；qwen gaps[0.127→0.273] 低层残 0.13 弱方向成分——**无同剂量同范数意义下类对轴协同证据**）。
上一轮（12-16 22:50）P4375（**`NO_GEO_PREDICTOR 双模型`**：零 GPU 探索性——rand 逐方向预测可用率与五件方向几何特征[三轴投影/pair cos/面内能量/dose_dir]全部 |ρ|<0.35[最高 0.17]——P4372 双峰残差排除第一族几何解释，来源登记=基线位形/读出非线性/原型偏差）。
上一轮（12-16 22:50）P4374（**`CONTENT_IDENTITY qwen|SCATTER_DESTROYED gemma`**：GPU 每模型 ~11s——错类 donor 重放 qwen donor_kd=**0.869**/own_kd=**0.000**/samed 0.951 → **fullD 类改写完全由注入内容身份决定**[P4371 ORTH_GAIN trivial 解释因果对照定案]；gemma donor_kd 0.551 未达门不引用；锚=fullD am 位级 dev=0.0 双模型）。
上一轮（12-16 22:41）P4372（**`MIXED_COORD_PARTIAL`**：零 GPU——rand 塌缩类第三族假设[联合三轴坐标+类原型]：qwen margin +0.142 CI[0.114,0.171] 过门但规则效度弱 0.669、逐方向双峰 0→0.99；gemma margin +0.094 CI[0.068,0.122] 贴门且效度强 0.915——P4370「双重无关」弱化为部分坐标可预测，机制开放）。
上一轮（12-16 22:41）P4371（**`ORTH_GAIN+NO_SYN`**：GPU 每模型 ~11s——**P4369 跨相位两项声明勘误定案**：①「Δ=0.52 U_src 外干涉」=λ vs λ² 剂量标度混淆[P4340 flip_stats 实为 own 率+srcdm_c4 0.7355≈P4369 full_c1 0.7357 位级吻合]；②λ² 协同未获剂量匹配复验[gap 0.063/0.037<0.10]；fullD(λ 剂量全空间)own 0.99/0.46=**换读内容级 trivial 写入**[D=donor−recipient 态差，donor 含 kd 类内容；gen==kd_cls=0 排除 recipient 生成流字面 kd 词]——不作结构化写通路证据；锚 dev=0.0/0.0002/0.0025；符号定案=轴 ±=kd/ks 对称吸引子两侧）。
上一轮（12-16 22:24）P4370（**`RANDDRIFT_STATE`**：rand 大剂量塌缩类机制——逐句 delta 对齐预测比常量基线更差[qwen 0.414<0.563/gemma 0.374<0.461]；P2=U_src 投影主轴+符号亦否定——rand 塌缩类与方向几何双重无关[后被 P4372 弱化]，机制开放）。
上一轮（12-16 22:16）P4368（**`THEORY_COMPOSITION_v3.51`**：P4367 并入——同源定理+质心轴层级定案+律 2 补充条款[类方向控制全谱：受控注入→类改写→γ2 边界跨越→γ≥4 端点吸引子]）。
上一轮（12-16 22:15）P4367（**`CENTROID_DOMINATED_GLOBAL_ZERO`**：v3.50 开放问题 5 闭环，零 GPU——全局 pooled_mu 精确零向量[对称材料结构性抵消，质心轴非全局对象]；类对分组质心谱=类对轴结构[qwen 动物↔家电 pair_mu cos 0.9908≈PCA1 同向量]；判决 CENTROID_DOMINATED 双模型；教训=unit() 零范数守门缺失[NaN 传播不崩溃]）。
上一轮（12-16 22:12）P4366（**`THEORY_COMPOSITION_v3.50`**：P4363/P4364 并入——律 2 升 v3.11：摧毁 regime 附加条款[伪机会水平撤销]+主轴几何附加条款[类对连接轴]+G-SIGN 门测错维度登记）。
本轮（12-16 22:10）P4365（**`REPORT_STANDARD_V1_DUAL_CALIBER`**：队列 25③闭环——previews/REPORT_STANDARD_v1.md：双口径原则[聚合=量/结构=机制，机制判决禁只依赖聚合]+PREREG 五元组强制+机制级 report 最低配置+9 条历史口径事故索引+判决命名纪律[门标签与实质冲突时形式判决不变+登记性解读]）。
上一轮（12-16 22:09）P4364（**`MAIN_AXIS_FRAME_DIVERGENT_ENT_ROBUST`**：队列 25②闭环，零 GPU——跨实体 ROBUST[LOO min 0.977-0.999 全步过 0.95 门]/跨帧 DIVERGENT[qwen PCA1 0.896→0.38-0.43、gemma 0.727→0.19-0.22]/**类对身份闭合=主轴两端类与 P4363 吸引子逐模型精确一致**[qwen 轴0↔动物/家电 step0 cos 0.896、gemma 轴1↔动物/水果 0.62-0.69]；新定理级结构=主轴=类对连接轴；跨帧分化=生成态差分场重组[端点类身份不变→吸引子跨步稳定]；split-half 低值=σ1/σ2=1.20 近简并伪影；supp 补全三轴×类对矩阵）。
上一轮（12-16 22:04）P4363（**`DESTRUCTION_REGIME_ATTRACTOR_CLOSED`**：队列 25①闭环，GPU 每模型 <11s——**摧毁 regime 定案=方向依赖确定性单类吸引子塌缩**：qwen 轴0 +γ≥4 全 4 步 100% 塌类2家电/−γ8 100% 塌类1动物；gemma 轴1 +γ8 100% 类1动物/−全档 100% 类0水果；**P4347「塌缩机会水平 1/3」=伪机会水平**[聚合 flip=1/3 来自 kd 边际均匀×固定吸引子，非均匀随机]；G-SIGN 败新解释=符号信息编码在塌缩目标类里[f门测错维度]；rand_c8 塌缩目标逐步漂移[开放]；A0/P4347 跨相位锚全 dev=0 位级；教训=聚合 own_rate 口径下「机会水平」判据必须先验 kd 边际+逐句 argmax 结构）。
本轮（12-16 21:29）P4349（**`THEORY COMPOSITION v3.44`**：信息载体定形+三源记账+摧毁 regime 定界+律 2 v3.7 方法门槛四件套[新增符号对照]）。
上一轮（12-16 21:28）P4348（**`USRC RANK SENSITIVITY`**：U8 匹配臂 ms8=0.323/0.326 vs top-3 0.218/0.230=rank 4-8 仅 +0.10[qwen PARTIAL_RANK/gemma RANK3_SUFFICIENT 判决异名同值，门界 0.10 过锐]；rand 干净 0.0-0.036；截断混杂闭合=主体损失在 top-3 内/读出侧）。
上一轮（12-16 21:26）P4347（**`SYNTHETIC FIXED AXIS DOSE SWEEP`**：固定方向合成注入——双模型 RAND_FORCING_DOWNGRADE（rand@8× 击穿门）；关键结构=γ≥2 全部臂塌机会水平 1/3（摧毁 regime，±主轴/rand 同塌、G-SIGN 败）；低剂量合成零效应 vs P4346 D 导出单轴 0.477=信息在逐行带符号系数；教训=阶梯封顶 2×+report 逐步全表）。
上一轮（12-16 21:23）P4346（**`INJECTION AXIS COMPOSION DECOMP`**：逐轴 ρ 弱[|ρ|max 0.19]=PARTIAL_AXIS_LOCUS；未设门强发现=轴间抵消干涉——单轴臂 0.477/0.273>全 3 轴臂 0.218/0.230（更小剂量更高翻转）；主轴模型特异 qwen 轴 0/gemma 轴 1；教训=dict 嵌套括号+report 键 str/int）。
本轮（12-16 21:17）P4344（**`RESIDUAL GAP GEOMETRY LOCUS`**：零 GPU——margin 层内 ρ(flip@matched, s_i) qwen {−0.21,−0.12,−0.14,−0.05}/gemma {−0.39,−0.40,−0.20,−0.14} 零正相关、gemma pooled −0.30 显著负；cross-Gram U_late@U_src 主余弦仅中度降[qwen 0.91/0.88/0.73→0.79/0.49/0.35]；复现锚 dev≤6e-5；P4340 report 缺逐步表改用 gate 聚合锚[纪律缺口登记]；教训=嵌套推导式括号配对+report 必须含逐步全表）。
本轮（12-16 21:13）P4343（**`THEORY COMPOSITION v3.42`**：生成态面三因子定形=①投影稀释②门槛抬升③部分几何偏移；判决史精化 几何切换→纯剂量→三因子连续过程；律 2 v3.5+方法门槛三件套）。
上一轮（12-16 21:12）P4342（**`BASE MARGIN COVARIATE DECOMP`**：margin 四分位分层+LS——RESIDUAL_EFFICACY_LOSS 双模型一致，同边际 gap1=0.58/0.71、beta_is_late −0.20/−0.48=效能损失非边际假象；late 内 c50 随边际层 1.36→2.48=门槛效应真实但次要；修正 P4340「8× 完全恢复」为残差缺口 ~0.2；教训=valid 口径 ks 非 kd+逐步收集 valid 掩码维度）。
上一轮（12-16 21:07）P4341（**`THEORY COMPOSITION v3.41`**：生成态面机制改写=投影稀释+门槛抬升，通道拓扑存活；律 2 v3.4+双量记账原则）。
本轮（12-16 21:06）P4340（**`SRC DOSE MATCHED ARM GEN`**：逐行剂量匹配+阶梯 c∈{1,2,4,8}+f3_dm 同构+rand 对照——P4338 位级复现 dev 全 0.0；同剂量效能真实降 4×（qwen 0.808→0.22，与 base_med 翻倍方向一致）但 8× 剂量完全恢复步 0 水平 0.78≈0.808=U_src 通道存活、「几何切换」读法否定；剂量响应 ρ=1.0 全步 8/8；rand≤0.0145 干净；f3_gain +0.055/+0.034=F3_MIXED；律 2 生成态面修订=生成把类信息从 U_src 投影稀释+写入门槛抬升，非移出可写子空间；硬伤=base 边际协变量未分离/U_src 仅 top-3/c4 天花板；教训=报告组装前先统一 flip_ 键名）。
本轮（12-16 20:58）P4339（**`THEORY COMPOSITION v3.40`**：律 2 四层定形=规则+机制+响应+**生成态面**（延续 token 实时改写状态帧族归属，qwen 生成态零反例）；端点 regime 前置条件（判决位/续写位/列举位分类后再判 flip）；维内符号×剂量结构分化；gemma 单步稳健×多步生成脆弱并存。开放问题：src_dm 剂量匹配臂/gemma 自然种子/生成步帧族归属分类/L0 坐标构成）。
上一轮（12-16 20:56）P4338（**`GEN STATE RULE2 TEACHER FORCED`**：teacher-forced 贪婪生成检验律 2——qwen=RULE2_GEN_MAINTAINED（生成 吗？ 把状态在线切换进疑问帧族：src 0.808→0.026 死、f3 保持 0.677 活，律 2 生成态零反例+帧族几何=生成组织坐标）；gemma=GEN_ENDPOINT_INFO_DEATH（生成退化列举循环，flip_self 0.99→0.04 全面崩=多步生成几何脆弱）；硬伤=qwen dose_src 3.5× 降未做剂量匹配臂[下轮候选 src_dm]+gemma 生成质量差）。
上一轮（12-16 20:35）P4337（**`UF3 U1 AXIS SIGN DOSE SWEEP`**：u1 剂量符号扫描——gemma H2 负剂量救回 0.039→0.431 超全三维 0.363=u1 反号分量即 H2 衰减主因；H4/H5 亦负优、H1/H3 正优（G-SIGN 0.065 险败=门设计教训）；qwen u1 正剂量单调 0→0.51 无符号翻转；u2 对照干净。维内角色分化精化为「维内符号×剂量结构分化」，跨模型双向互补[gemma 死轴 u1=qwen 活轴]；教训=符号类门应按帧计数）。
上一轮（12-16 20:28）P4336（**`S6 ENDPOINT CONTAMINATION RECHECK`**：零重采全词表读出——S6 top1=说法/东西/逻辑（多候选名词续写位），类词名词化提权 10-100 倍（动物 rank 15 vs S3 181.5）但排序受「这种+名词」先验污染；qwen 崩溃=先验压弱类信息，gemma 提权弱端点不退化；S6 反例降权为混合 regime 反例，律 2 阈值面排除该帧后维持；教训=端点 regime 应先分类再设门+后台任务须全绝对路径）。
上一轮（12-16 20:14）P4335（**`THEORY COMPOSITION v3.39`**：律 2 三层定形=规则面（v3.1 维持）+机制面（帧特异几何 L0 即分岔无中层开关，P4329）+响应面（qwen 阈值型/gemma 连续谱语义类型排序，P4331）；U_F3 维内角色分化（qwen u1u3+剂量门控/gemma u2u3+u1 反作用，P4330）；gemma 全深度弥散非加性定案（P4334）。开放问题：S6 复核/u1 机制/生成态检验/L0 坐标构成/仪器面分离）。
上一轮（12-16 16:31-20:15）四相位：P4329（**`SENTENCE FINALITY LAYER ATTRIBUTION`：qwen CONCORDANT（L_geom=L_caus=0）/gemma DIVERGENT（门判据缺陷）——核心=帧特异写入几何从 L0（embedding）即分岔、全程保持，不存在中层换位开关**；G0 vs SRC 全层 top1 仅 14-24°、G5 全层 66-84°（qwen）；LOO 类读出两帧全程 0.84-1.0=信息在场变的只是几何；与 P4309 写入端坐标系自始独立在帧族层面复现。工程：kv_bf 流式加载→批维扫描（A=nl+1 副本单遍）+RESIDENT 运行时上调 40 倍提速；主角度公式事故（U1.T@U2 谱恒 [1,1,1]→角度恒 0）修复+45° 陷阱；gemma 批组成敏感须单副本批（group=1）；4 次链重启全部先落盘零损失）→P4331（**SUFFIX GRID：qwen RULE_QWEN_BREAK|GEMMA_GRADIENT**——qwen 10/11 帧全灭（0.013-0.070）除 S6 这种=0.1000 门界+退化帧（nv=100/self 0.55）；gemma 连续梯度 0.336-0.558 且内容后缀（这种/的时候）>标点/语气词，梯度非距离单调）→P4330（**UF3 DECAY：qwen DECAY_DOSE**（剂量匹配救回 H2 0.655→0.865，f3_dm 全帧 ≥0.70）**/gemma DECAY_AXIS**（u1 轴反作用 0.039，u2u3 对 0.539>全三维 0.363）——3 维充分是并集意义，维内角色分配模型特异）→P4334（**RES RECHECK：MODEL_PROPERTY**——gemma 残差弥散（eff_dim 175/Gini 0.165/top1% cell 5%）与 qwen 同型，且 early/mid 残差 0.50/0.60>late 0.277=全深度弥散非加性；P4325 维持）。
本轮（12-16 15:33-16:30）六相位连环：P4322（**F3SUBSPACE_CONFIRMED/PARTIAL_STMTSHARE_DIM3**：换位确证+嵌套写入，F3 子空间超集性+3 维充分+几何分离 51-77°；base 位级锚 0.0e0）→P4323（**NORMCTRL_SURVIVES/PARTIAL**：逐行幅度匹配排伪影，超集属 3 维联合注入非主轴；qwen 全局扰动敏感新登记 rand@stmt 0.28-0.30）→P4324（**MAPPING_MIXED**：疑问标记不是触发因子[G4 反例]；簇规则缺陷登记）→P4325（**THREEFACT_FAMILY_DOMINANT**：家族捆绑 +0.349 ≫ 代际 +0.089 > 规模 −0.045；gemma res 0.353 离群=异结构；INV_EFFDIM3 极差 0.178 确证）→P4326（理论 v3.37）→P4327（**BLIND5_FAIL/PARTIAL**：⑤a/b 句号/类词中置 src 死亡证伪语态层版）→P4328（**理论 v3.38：律 2 v3.1=src 写通路存活 ⇔ 类词占据句尾 token 位置**，12 帧 0 反例 qwen；F3 簇重定义=非类词收尾帧族；盲预测记分①√②P③√④×⑤×）。勘误：P4324/P4327 report base_own_rate 分母 780 bug（nv/flip 正确，判决不受影响）。现役理论 v3.38；盲预测记分①√②P③√④×⑤×。
P4319（**`M2 XMATERIAL`：qwen XM_FAIL / gemma XM_PASS 池化，结构化=载被子空间按帧族条件化**，GPU 8m39s+38s+零 GPU 重放）：源子空间（PCA3_SRC/CONF3_SRC 冻结零重采）×新材料（3 新帧×6 类对×26 新实体=468 对）。**陈述帧强迁移**（F1 算 0.808/0.948，F2 归入 0.657/1.000），**疑问帧（算不算…呢）塌缩跨模型复现**（pca3_src 0.013/0.117）且 full 翻转高（0.974/0.987）+base_own_rate 0.97+（读出位置伪影排除）+F3 delta 仍低维集中（top3 0.60-0.68）但**子空间换位**（src vs F3-ins 主角度 38-76° vs F1/F2 11-25°）；能量-行为分离二次确认。
P4320（**`SCALE THIRD POINT`：Q4B/Q7B 均 ELEMFACT_DOMINANT_GEARS0_AXIS_NA**，GPU 22.2min+24.7min）：**k 槽 late eff_dim 2.91/2.95/2.97 跨三族三规模恒定=三维类条件不变量**；k 槽占比非规模单调（qwen 族内 4b 0.583>14b 0.538>7b 0.480），账本清晰度=家族×架构×配方属性；G-QE 四模型全过；ADDITIVE_FIELD 维持。
P4321=理论 v3.36 落盘（previews/THEORY_COMPOSITION_v3.36.md：低维集中律 v2=帧族条件化载子空间+三维不变量；AX1 二次收窄、AX2 升 [C,C,C]）。工程：P45.batch_prep 潜伏 bug（mx%8==0 时 width 断言崩）本地化修复 batch_prep_safe（p4319/p4320 内置，冻结共享模块未动）+selftest 宽度陷阱。
P4318=SAE 配置提案落盘。盲预测记分：①命中②PARTIAL③PASS④证伪。 P4301（`AXIOM_TABLE_7_COMPLETED_1FULLCLOSED_2NOSPLIT_4OPEN_GAPS`，零 GPU）：七公理存在性向量——AX1 [C,P,P]/AX2 [C,O,O]/AX3 [C,P,O]/AX4 [C,P,O]/AX5 [C,C,P]/**AX6 [C,C,C]**/AX7 [O,C,C]（交付=previews/MODE_ALGEBRA_AXIOMS_M1_v1.md）。P4302（**`GLMPROP_NOFLIP_AMP_RANDOK`**，GPU 1m49s）：**AX7 盲预测①命中三模型图景闭合**（qwen +1.071/gemma +0.920/glm +2.167 全无翻号——「传播翻号总在读出级」三模型规律；amp 谱 19.8≫1.30≫0.96 三档；垂直镜像 glm≈qwen 型，gemma 不镜像）。P4303（**`QWRITE_L1MIXED_MODENOSPEC_NA`**，GPU 53min+零 GPU replay）：**AX4 qwen 格维持 PARTIAL 且形态分化具体化**——L_write=39 与 glm 同，但集中度 MIXED 0.4716（glm 0.911）、写入场谱平坦 PR=0.000、绑定弱（k1 |bind|=0.054）、模式 KO 广谱非类特异（p=0.148，rand 臂 1% 惰性证明装置有效）——**「模式×支撑集门控合作」是 glm 形态非跨模型普适；读出/传播规律跨模型普适 vs 实现形态模型特异=新分化图景**。P4303 含 PREREG v1.1 仪器口径修正（P4285 G-CONS 门受 bf16 大数相消噪声支配：f32 重算基准恒等 3e-6 确证，主门改 L_write 层 f32 抽查）；main 分析段 KeyError 崩于 raw 落盘后（先落盘纪律生效零损失）→ replay stage 从 npz 重放判决。前轮：P4297（GPROP_NOFLIP_NOAMP_RANDOK）/P4299（实体单元修正）/P4300（LOO 0/3 模式承载=类属性）。P4304=理论 v3.32。P4305（**`ELEMFACT_DOMINANT_GEARS0_AXIS_DIVERGENCE`**）：qwen 全槽与 glm 逐字同格同分——AX2 qwen→C，账本形态跨模型复刻。P4306（**`GEMELEM_MIXED_GEARS0_AXIS_NA`**）：gemma 4b MIXED（主效应 .413/残差 .352）——AX2 定 [C,C,P]，规模梯度两点趋势。P4307（**`KDIR_0OF3_ALIGNED`**）：类词槽主效应方向与 unembedding 类词行三模型全正交——写入端/读出端坐标系分离。P4308=理论 v3.33 落盘（previews/THEORY_COMPOSITION_v3.33.md）+盲预测④冻结。P4309（**`TRANSFORM_NONLINEAR_CONFIRMED`**，零 GPU）：全层 cos 无中间层峰（9 词全 False；gemma 单调上升型）——**换算层线性分支证伪，写入端坐标系自始独立，读出竞争在 logit 域合成**。P4310（`KDIR_WRITING_DISTINCT`）：终止符混杂排除。P4311（`MODESET_PARTIAL`）：绑定组真实非独占。P4312（`BLIND3_PASS`）：盲预测③命中。P4313=理论 v3.34。P4314（`M2PRE_FAIL`）：构型特异性修正为低维承载。P4315（`OVERLAP_22deg_LOOPASS`）：主角度 2/3 同轴+LOO 泛化。P4316=理论 v3.35（低维集中律）。P4317（`AX3_NULL`）：第三轴归属开放+k 槽分离坐标系。**P4318=SAE 配置提案落盘（tests/glm5/p4318_sae_config_proposal.md：SAE 价值定位=可解释性/稀疏性非充分性；推荐 D→C 链=qwen3-1.7b 参考字典验证→14b/4b 正式字典 proposed；gemma-scope 无匹配版；盘点副产物=qwen3-4b/qwen2-7b/qwen3-1.7b 在盘，规模梯度第三点可直接排 GPU 相，磁盘余 144G）。盲预测记分：①命中②PARTIAL③PASS④证伪。**下一步=①M2 主检验 LOO 泛化框架（GPU 中量：跨材料低维子空间泛化——需另采材料态，PREREG 待写）②规模梯度第三点（GPU：qwen3-4b↔14b 族内+qwen2-7b 跨代，P4305/P4306 口径直接移植）③SAE 自训 D→C 链（待用户授权 proposed）④gemma 谱系采集（>3h 进 proposed 待授权）⑤旧账（P3998 三问等）。****唯一现役记录=`research/glm5/docs/AGI_GLM5_MEMO.md`。**


## 1. 三线定位

- **T 线记分**：D4 ✅、D2 ✅、L2 CLOSED_WITH_REFRAME、D5 PARTIAL、T3 PARTIAL。
- **理论现役**：`research/glm5/docs/previews/THEORY_COMPOSITION_v3.30.md`（残差场传播固有轴+PC0 三重身份；v3.29 全部维持）。
- **定理清单现役**：`research/glm5/docs/previews/THEOREM_INVENTORY_v1_31.md`（…+T15 可计算化 P4271+盲预测闭环 P4272+矩阵级帧泛 P4274+移除签名修正 P4275+残差背景依赖/载体 P4277+载体因果确证 P4278+轴普遍性/线性载体否定 P4279+增益谱 P4281+跨模型移植/直通证伪 P4282/P4283；CLOSED 5+CR 5/OPEN 0/PARTIAL 4）。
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

### ⑥ 下轮建议（2026-12-16 09:45 更新）
- **🆕 P4417 OBJECT_ATTR_EDIT 实体×属性定向编辑（用户授权立项 2026-12-17 17:54，PREREG v1 冻结于 tests/glm5/p4417_PREREG_v1.md；改号说明：原取号 4416 与 main agent SAE_C1_4X PREREG[17:46] 撞号让位）**：
  Δh = 跨实体平均色差方向（黑−红，从 P4413 冻结态离线算+槽方向正交化）注入 L39 末列，dose {0.5,1,2}；
  门：G-FLIP（留出 argmax 红→黑 ≥50%）+ G-SPEC（非色槽位移 ≤1/10 色槽）+ G-GLOBAL（18 组合位移 min/max ≥0.5）+ G-RAND（同范数随机臂 <1/5）。
  判决 OBJEDIT_{GLOBAL_OK|NEEDS_LOCAL}_{LEAK_FREE|LEAK}_{FLIP_*}_{RAND_*}；预计 GPU ≤0.5h 零训练（3h 规则内可直接跑，但 SAE_C1_4X[4416] 独占 GPU 期间不排）。
  **⭐ 排期指令（用户 2026-12-18 03:27 授权）：P4418 完成后立即插入本相，先于 P4419/P4420 运行**（SAE 三连顺延约 0.5h）；P4418 训练中不得打断。
  材料：P4413 states_glm.npz 全场复用；selftest 需零向量注入 dev=0 + 当日重锚。

- **🆕 P4413 PART_STATE_SLOTS 部分与状态槽析因（用户授权立项 2026-12-17 09:27，PREREG v1 冻结于 tests/glm5/p4413_PREREG_v1.md）**：
  6 实体×3 部分（皮/瓤/核）×3 状态（新鲜/熟透/放久）×5 色词 = 270 句网格 + 90 无状态锚句 + 18 典型色锚；
  预注册预测 P1 实体×部分>实体×颜色（部位绑定挂名词侧，G-QE 同构）、P2 状态×颜色显著（放久拉黑=属性版帧开关）；
  门：G-PART/G-STATE/G-BIND/G-EDIT（加性重构残差 <15% → EDIT_ADDITIVE=OBJECT_ATTR_EDIT 的 Δh 全局书写；≥15% → EDIT_GEAR=须带实体×部分修正项）。
  判决 PSLOT_{PART_*}_{STATE_*}_{BIND_*}_{EDIT_*}；预算 ≤1h GPU 零训练。
  定位：OBJECT_ATTR_EDIT（西瓜瓤红→黑全物体特异性编辑）的前置——本相判决决定其 Δh 书写形式。
  注意：gpt5 档案 Phase 3206/3210 果皮果肉选色为行为级旧工作，勿混淆引用其数值。

- **🆕 P4412 COLOR_AXIS 颜色属性轴与连续属性维（用户授权立项 2026-12-17 08:53，PREREG v1 冻结于 tests/glm5/p4412_PREREG_v1.md）**：
  13 实体×8 色词网格（104 句）+ 实体色坐标材料 + 形状/尺寸对照臂；门：G-DIM（颜色槽 eff_dim ≤4）+ G-ORDER（色谱排序 q999）+ G-INJECT（≥5× 对照臂）+ H4 双坐标系判别（颜色轴 vs 13 类轴 cos 分布）。
  判决 COLOR_{AXIS_LOWDIM|FIELD_DIFFUSE}_{ORDER_*}_{INJECT_*}_{COORD_*}；诚实边界=单模型单相，8 色词离散刻度只支持"排序"不支持"连续度量"表述。
  预计 GPU ≤0.5h 零训练（3h 规则内可直接跑）；材料复用 P4020 实体表 + P4246 类轴体系 + P4284 ANOVA 管线。
  注意：历史 color_*（Phase 897-947/color_reuse/atlas/b39）为旧代冻结档案，方法论无 PREREG，勿混淆引用其数值。

- **🆕 P4411 NEURON_EDIT_MINL1 参数级定向编辑（用户授权立项 2026-12-17 05:02，PREREG v1 冻结于 tests/glm5/p4411_PREREG_v1.md）**：
  min-L1 逆问题求最小激活编辑（Δh=μ_动物−μ_水果，W_down L39，ε 三档）→ 神经元名单+幅度；
  门：G-SPARSE（≤200/1.5%→SPARSE）+ G-FLIP（留出 ≥30%）+ G-SPEC（≥5× 随机臂）+ INTERFACE_{NEURON|AXIS|TIE}（A vs rank-3 合成轴 C 臂）。
  H5 用户工作假设入册：机制精确到神经元、小模型粗糙致逆向受损——DENSE 判决不自动否定，跨规模判别（qwen3-14b 稀疏度对照）为后续。
  预计 GPU ≤1h 零训练（≤3h 规则内可直接跑）；判决命名 EDIT_{SPARSE|INTERMEDIATE|DENSE}_{FLIP_*}_{SPEC_*}，DENSE+FLIP_FAIL 合法（=轴级编辑接口成立）。

- **🆕 P4298 MODE_ALGEBRA_MINACTION 模式代数与最小性纲领（用户授权立项 08:48，PREREG v1 已冻结于 tests/glm5/p4298_PREREG_v1.md）**：
  纲领性大任务（M1 公理化零 GPU / M2 最小性主检验=模型分解 vs SAE/PCA/随机基同精度比模式数 / M3 代数外推盲预测锁箱 / M4 干预通道接口闭合）。
  **非插队项**：main agent 按进程自行分析排期；建议 M1（零 GPU 公理化+INVENTORY 升级）可随时插入空闲窗口，
  M2 需 GPU 且依赖 SAE 基线配置，适合排在传播对照/跨模型复制窗口之后。
  判决命名 MINACTION_{MODEL_WINS|PARTIAL|BASELINE_WINS}_{GEN_HIT|GEN_MISS}，BASELINE_WINS 为合法判决。
  **⚠️ M1 输入提示**：P4300 模式稀疏性（9/11 类有模式）应纳入公理域定义（模式承载=类属性）。
- ✅ 已完成（12-16 上午后段本轮）：P4297 gemma 传播对照（GPROP_NOFLIP_
  NOAMP_RANDOK，**翻号读出级跨模型成立**+传播动力学分岔；锚 bit 级
  BATCH 48→72 修复；p4297_gprop_trace/）；P4299 实体单元异质性+
  构造性发现（VERT_ENTUNIT_EMIRROR_QSTABLE_RANDACT，**ro 列恒等=
  因果必然+P4292 样本量修正 36 实体单元+P4295 pair 口径勘误+
  垂直再生=方向通用机制**；p4299_vert_perpair/）；P4300 LOO 判别
  （LOO_0of3_TRUE_FAIL，**学科/水果确证无模式=模式承载类属性**；
  锚臂 bit 级全链复现；p4300_loo_disc/）。
- **下一主线候选（按优先序）**：
  1. ~~P4298 M1 模式代数公理化~~ → **✅ 已完成=P4301**（`AXIOM_TABLE_7_COMPLETED_1FULLCLOSED_2NOSPLIT_4OPEN_GAPS`；
     交付 previews/MODE_ALGEBRA_AXIOMS_M1_v1.md；三个盲预测冻结）。
  2. ~~glm 传播对照~~ → **✅ 已完成=P4302**（`GLMPROP_NOFLIP_AMP_RANDOK`，
     AX7 盲预测①命中三模型图景闭合）。
  3. ~~qwen 写入端口径复制~~ → **✅ 已完成=P4303**（`QWRITE_L1MIXED_
     MODENOSPEC_NA`：AX4 qwen 维持 PARTIAL+形态分化图景；PREREG v1.1
     G-CONS 口径修正；replay 机制沉淀）。
  4. **qwen 全槽析因（GPU）**：P4284 口径移植，补 AX2 qwen 格。
  5. **类词槽效应 vs unembedding 行 cos**（零 GPU 旧账）：P4284
     类词主效应方向与 lm_head 类词行对齐度。
  6. **垂直↔margin 逐实体对位另号**（GPU 重采）：g 位状态+行级
     margins——垂直分量与读出翻号的逐实体因果链。
  7. **模式承载类属性分析**（零 GPU）：有/无模式类域属性对比
     （分界≠抽象度，水果反例）。
  8. **理论 v3.32 候选**（零 GPU）：并入 P4297/P4299/P4300/P4301
     （读出级翻号跨模型+实体单元修正+模式稀疏性+公理表）。
  9. 哺乳动物非配对设计另号；旧账维持（P3998 等）。
- **🆕 2026-12-16 15:50 更新（本轮）**：
  - ~~M2 主检验 LOO 泛化框架~~ → **✅ P4319**（qwen XM_FAIL/gemma XM_PASS
    池化；载子空间按帧族条件化=陈述系词族共享/疑问帧换位；详见 MEMO
    Phase 4319）。
  - ~~规模梯度第三点~~ → **✅ P4320**（Q4B/Q7B 均 DOMINANT_AXIS_NA；
    三维不变量 eff_dim 2.91-2.97；占比非规模单调；详见 MEMO Phase 4320）。
  - ~~理论 v3.36~~ → **✅ P4321**（previews/THEORY_COMPOSITION_v3.36.md
    现役；AX1 二次收窄+AX2 升 [C,C,C]）。
  - ~~F3 换位子空间定位~~ → **✅ P4322**（CONFIRMED/PARTIAL_STMTSHARE_DIM3；
    嵌套写入结构=陈述子空间单向失效+F3 方向超集；详见 MEMO Phase 4322）。
  - **下一主线候选（按优先序）**：
    1. **帧族→子空间映射方向扫描**（GPU 中）：什么语言特征决定写通路
       分离（疑问标记/句尾语气词/类词位置）——新帧网格（陈述/疑问/否定/
       祈使 × 类词末/类词中）U 提取+交叉注入。
    2. **幅度匹配对照臂**（GPU 小）：排除 P4322 硬伤①（U_F3@陈述帧高翻转
       可能是帧级大位移放大）。
    3. **账本占比三因子分离**（P4320 遗留，零 GPU 分析）。
    4. **理论 v3.37 候选**（零 GPU）：并入 P4322 嵌套写入结构。
    5. SAE 自训 D→C 链（>3h proposed 待授权）；gemma 谱系采集（>3h
       proposed 待授权）；旧账维持（P3998 等）。
  - **下一主线候选（按优先序，2026-12-16 20:15 更新）**：
    0. ~~理论 v3.39~~ ✅ P4335 闭环（现役 v3.39）。
    1. ~~S6 退化帧复核~~ ✅ P4336 闭环（REAL_STATE_CHANGE_CANDIDATE：混合
       regime 端点——S6 反例降权，律 2 阈值面维持）。
    2. ~~u1 反作用机制~~ ✅ P4337 闭环（STABLE_ANTIALIGN：u1 反号分量=H2
       衰减主因；维内符号×剂量结构分化；qwen u1 正单调无翻转）。
    3. ~~生成态检验~~ ✅ P4338 闭环（qwen RULE2_GEN_MAINTAINED/gemma
       GEN_ENDPOINT_INFO_DEATH；律 2 升级为生成态定理 qwen 版）。
    4. ~~理论 v3.40~~ ✅ P4339 闭环（现役 v3.40：律 2 四层+regime 前置）。
    5. ~~src 剂量匹配臂~~ ✅ P4340 闭环（PARTIAL_DOSE_MIXED 双模型一致：
       同剂量效能降 4×但 8× 剂量恢复步 0 水平=通道存活，「几何切换」
       否定；律 2 生成态面修订待 v3.41 并入）。
    6. ~~理论 v3.41~~ ✅ P4341 闭环（现役 v3.41）。
    7. ~~base 边际协变量分解~~ ✅ P4342 闭环（RESIDUAL_EFFICACY_LOSS
       双模型一致：同边际 gap1=0.58/0.71、beta_is_late −0.20/−0.48=
       部分几何偏移真实存在非边际假象；c50 随边际层升 1.36→2.48=
       门槛效应真实但次要；层 3 step0 稀疏登记）。
    8. ~~理论 v3.42~~ ✅ P4343 闭环（现役 v3.42：生成态面三因子=
       稀释+门槛+部分几何偏移，律 2 v3.5）。
    9. ~~残差 gap 几何定位~~ ✅ P4344 闭环（GEOMETRY_LOCUS_ABSENT 双模型
       一致：margin 层内 ρ(flip@matched, s_i) 零正相关[gemma pooled
       −0.30]，cross-Gram 主余弦仅中度降——效能损失不可定位于行级
       方向占比；第三因子改写为「读出侧效能损失（机制未定位）」，
       三候选=读出非线性/U_src 轴间构成/高阶交互）。
    10. ~~理论 v3.43~~ ✅ P4345 闭环（现役 v3.43：第三因子改写+定位
        义务；现役律 2 v3.6）。
    11. ~~注入轴间构成分解~~ ✅ P4346 闭环（PARTIAL_AXIS_LOCUS；未设门
        强发现=轴间抵消干涉：单轴臂 0.477/0.273>全 3 轴臂 0.218/0.230；
        主轴模型特异 qwen 轴 0/gemma 轴 1）。
    12. ~~纯合成注入剂量扫描~~ ✅ P4347 闭环（双模型 RAND_FORCING_
        DOWNGRADE；摧毁 regime 定界=γ≥2 全臂塌机会水平 1/3、G-SIGN
        败；信息在逐行带符号系数不在轴方向）。
    13. ~~U_src rank 敏感性~~ ✅ P4348 闭环（rank 4-8 仅 +0.10，top-3
        未截断主要信号；rand 干净）。
    14. ~~符号-kd 行级互信息~~ ✅ P4350+P4351 闭环（编码层/行为层
        双层分离；SIGN_LOST 经第二基复核降级为基假象）。
    15. ~~理论 v3.45~~ ✅ P4352 落盘（现役 v3.45，律 2 v3.8）。
    16. ~~幅度-kd MI~~ ✅ P4353 闭环（qwen 双通道/gemma 仅符号）。
    17. ~~编码-行为分离读出侧定位~~ ✅ P4354 闭环（断点=logits→
        argmax 转化段，qwen 0.362 vs gemma 0.127；s3a 门缺陷登记）。
    18. ~~理论 v3.46~~ ✅ P4355 落盘（现役 v3.46，律 2 v3.9）。
    19. ~~幅度/剂量偏相关分解~~ ✅ P4356 闭环（双模型 INDEPENDENT；
        P4353 gemma NOT_CARRIER 勘误=逐步口径假阴性）。
    20. ~~gemma 列举循环机理~~ ✅ P4357 闭环（类词 step1 特异跳升+
        首字拆分；频率先验否定；门基线缺陷登记）。
    21. ~~理论 v3.47~~ ✅ P4358 落盘（现役 v3.47，律 2 v3.9，方法
        门槛七件套）。
    22. ~~gemma 类词 step1 提升来源分解~~ ✅ P4359 闭环
        （SELF_EXCITATION_LOOP：+1.64/−0.81 双向反馈）。
        ~~理论 v3.48~~ ✅ P4360 落盘（现役 v3.48，律 2 v3.10
        五环节闭环）。
    23. ~~自激回路因果化~~ ✅ P4361 闭环（CAUSAL_SELF_EXCITATION：
        A−B=+3.45 p=2.4e-27；律 2 第五环节升级为因果证据；
        理论 v3.49 累积并入待做）。
    24. ~~理论 v3.49~~ ✅ P4362 落盘（现役 v3.49，律 2 v3.10 因果级）。
    25. ~~摧毁 regime 类分布直接验证~~ ✅ P4363 闭环（DESTRUCTURE_
        REGIME_ATTRACTOR_CLOSED：吸引子定案，伪机会水平修正）；
        ~~主轴跨实体/跨帧稳定性~~ ✅ P4364 闭环（FRAME_DIVERGENT_
        ENT_ROBUST：主轴=类对连接轴定理级结构）；~~双口径统一报告
        规范~~ ✅ P4365 闭环（previews/REPORT_STANDARD_v1.md）。
    26. ~~理论 v3.50~~ ✅ P4366 闭环；~~质心轴 vs 类对轴关系~~
        ✅ P4367 闭环（CENTROID_DOMINATED_GLOBAL_ZERO：全局质心
        精确零+同源定理 cos 0.99）；~~理论 v3.51~~ ✅ P4368 闭环
        （律 2 v3.11+类方向控制全谱）。
    27. SAE 自训 D→C 链（qwen3-1.7b 参考字典，>3h proposed 待授权）；
        gemma 谱系采集（>3h proposed 待授权）；旧账维持——巡检
        2026-12-16 22:25 完成：P6p/复合律已清偿（P4166 等），P3998
        三问=SAE 线挂起与上两项合并待授权；
        ~~rand_c8 塌缩目标漂移机制~~ ✅ P4370+P4372 闭环（部分坐标
        可预测 MIXED_COORD_PARTIAL，双峰残差开放）；
        ~~gemma 双轴 vs P4346 轴间干涉~~ ✅ P4369+P4371 闭环
        （剂量标度勘误定案，协同未定案）；
        ~~P4369 遗留=gemma U_src 内响应弱分歧分解~~ ✅ P4371 闭环
        （neg 臂=对称吸引子，非符号翻转）；
        ~~P4370 遗留=rand 塌缩类决定因素~~ ✅ P4372 闭环
        （MIXED_COORD_PARTIAL）；
        非对称材料全局质心检验（需新采集，登记）；
        ~~P4371 遗留=token 身份控制 orth 对照~~ ✅ P4374 闭环
        （CONTENT_IDENTITY qwen 定案：fullD=内容身份载体）；
        ~~P4372 遗留=qwen rand 双峰方向几何分解~~ ✅ P4375 闭环
        （NO_GEO_PREDICTOR，残差三候选登记）；
        ~~λ² 剂量域协同复制~~ ✅ P4376 闭环（范数分层：gemma 伪影
        撤销/qwen 弱方向残 0.13）；
        ~~P4375 遗留=rand 双峰残差机制分解~~ ✅ P4378 闭环
        （三因子未闭合：qwen BIMOD_BASE 弱证据/gemma UNRESOLVED；
         新候选=全维基线位形/token 级读出非线性/方向×句交互）；
        ~~换读内容→轴坐标位移映射~~ ✅ P4379+P4380 闭环
        （MAPPING_WEAK+确定性子轴限定：qwen 轴位移主要可读通道
        [wrong 臂 0.926]/gemma 方向-结果解耦；qwen 轴2 无确定性
        吸引子反例；γ=4 复核臂 raw 已落盘可复用）；
        冻结纪律缺口：P4340 report 未存逐步表（仅 gate 聚合+log），
        后续 report 必须含逐步全表（已入 REPORT_STANDARD_v1 §2）。
  - **下一主线候选（按优先序，2026-12-17 00:22 更新）**：
    0. ~~队列①②③收口三连~~ ✅ P4394(v1.2)/P4395/P4396 闭环（逃逸双
       regime/剂量面补全/τ 描述性分割）；~~理论 v3.58~~ ✅ P4397 落盘
       （现役 v3.58，律 2 v3.18：⑦‴收紧/⑧‴++双 regime+剂量面/dc=kd[wrong]）。
    1. ~~**dc2 撕裂行几何**~~ ✅ P4398 闭环（TEAR_VACUUM_COLLAPSE：真空塌缩
       定案——push/delta 互毁端点+类 0 旁观者相对胜出，非垂直分量非吸引子；
       ks1 基线余量豁免+sumP 同向对照 0/78）。
    2. ~~**γ=1 补点**~~ ✅ P4399 闭环（DOSE_THRESHOLD_LOWER_BOUND：内容赢
       四点单调 0.7115>0.6635>0.5865>0.375=阈值下界<γ=1；esc γ=4 峰谷形
       确认；pushM γ=1 深降 0.70）。
    3. ~~**gemma 双 regime 复制检验**~~ ✅ P4400 闭环
       （REPLICATION_ABSENT_MODEL_SPECIFIC：统一逃逸口径 0/624 零逃逸，
       双 regime+竞争窗口=qwen 特异；对称锚 pushP@dc==EP 全 1.0 跨模型共通）。
    4. ~~**理论 v3.59 落盘**~~ ✅ P4401 闭环（现役
       previews/THEORY_COMPOSITION_v3.59.md，律 2 维持 v3.18：⑧‴++ 真空
       塌缩机制化+剂量四点面+跨模型边界；方法增量三条）。
    5. ~~rand 双峰残差三候选~~ ✅ **总闭合**（P4404+P4405：
       F-NLIN 解耦[NLIN_MODESPEC_NOT_BIMOD_DRIVER]+F-INTERACT 实质
       [INTERACT_SUBSTANTIAL：交互置换 p<0.005+AIC full 优，方向主效应
       主导 69×/598×]+F-BASE 弱[P4378]→**双峰机制=方向级落类分裂+
       实质句×方向交互调制**）。
    6. ~~rand 后继：方向级落类分裂决定因子~~ ✅ P4406 闭环
       （SPLIT_INTERACTION_STRUCTURED_NO_GEO：句箱 KL 预测 split
       ρ 0.639/0.749+置换校准+几何全败——rand 残差链 P4370-P4406
       **总闭合**；方向随机身份×句交互结构化=分层混合第四例）。
    7. ~~理论 v3.60 落盘~~ ✅ P4407 闭环（previews/THEORY_COMPOSITION_v3.60.md：
       P4402-P4406 五案并入+分层混合家族四例+方法增量四条）。
    8. ~~SAE 自训 D→C 链·D 段~~ ✅ P4408 闭环（**SAE_D_PIPELINE_VALID**：
       自写 TopK SAE 8192×2048/k=32 于 qwen3-1.7b L26 residual，
       recon_var 0.8810≥0.85+dead 5.69%<10%+L0 恒 32.0，8000 步
       16.39M 观测 42m48s 一次通过；窄域语料诚实边界=管线验证；
       readout=维度索引占位待 C 段解码）。
    9. **C 段提案（下一候选）**：qwen3-14b/4b 正式字典——需 50-200M
       通用语料采集（在盘窄域不足）+装置复用（P4408 脚本为模板）+
       特征→token 解码补全（>3h proposed 待授权）；gemma 谱系采集
       （>3h proposed 待授权）；旧账维持（P3998 等）。
       ——队列可执行项已全部闭环，待新授权或新方向。
    7. ~~候选新方向：真空塌缩剂量边界 γ* / ks1 豁免定量规则~~ ✅
       P4402+P4403 闭环（VACUUM_WINDOW_BOUND_1_2：互毁 γ 无关+下边界
       γ∈(1,2) 指示层 ks2+上边构成熄灭；EXEMPTION_INTERACTION_PROTECT：
       加法规则一般层 0.897+ks1 层交互专属保护双层结构）。
        **⚠️⚠️ P4369 跨相位声明已二次勘误（P4371，以 P4371 为准）**：
        ①「Δ=0.52 U_src 外干涉」撤销=λ vs λ² 剂量标度混淆
        [P4340 flip_stats 实为 own 率；srcdm_c4 0.7355≈full_c1
        0.7357]；②λ² 三轴「协同」未获剂量匹配复验[NO_SYN
        0.063/0.037]；③fullD 0.99=换读内容级 trivial 写入[donor
        delta 含 kd 类内容身份]，引用「干涉/协同/fullD 重放」一律
        以 P4371 口径为准；理论现役 v3.52（律 2 v3.12）。
- **⚠️ 方法教训（本轮新增）**：
  ①**先落盘纪律**：verdict/raw 分析在任何报告组装前落盘（P4294
  报告段 float/dict 崩溃发生在全部分析后→GPU 33min 数据全丢重跑）。
  ②**shell `&` 后台启动被 SIGHUP 杀**（launcher 退出连带后台 job；
  用 run_in_background 规范通道）。
  ③**配对协议 token 长度预检**：多 token 类词系统性缺席等长配对
  材料（哺乳动物 24 对全排除）——词表设计阶段预检。
  ④**类轴置换不变量陷阱**：类词侧统计对实体维置换精确不变，null
  必须作用于轴-标签配对（P4284/P4293 两次教训）。
  ⑤对照臂基线采集必须与干预臂同构（P4292 v1）+点估计距门 <0.02
  必补 CI（P4291）——v3.31 §4 已制度化。
  ⑥**主角度函数必须用 cross-Gram U1@U2.T**（P4329 事故：U1.T@U2 的
  2560×2560 谱恒 [1,1,1,0…]→角度恒 [0,0,0]，几何全伪；selftest 需带
  非平凡混合角陷阱 [0°,45°]）。
  ⑦**kv_bf 引擎流式加载（RESIDENT=6GB）**：逐层 patch+续算每步重载
  非驻留层（~0.7s/步）不可行；批量臂用批维扫描（副本维并入 batch，
  每层每 chunk 只加载一次）+RESIDENT 运行时上调（仅速度不改数值）。
  ⑧**gemma 批组成敏感**（全副本批 rel dev 2.24%-20%，group=1 偏差 0）
  ——跨批比较前先跑批组成探针；双重型进程禁并发（页面文件溢出
  os error 1455）。

## 5. 速查表（近期轮次索引；详情回 MEMO）

- **P4273** 写入算子分解（GLM 写入线 L1+L2+L2.5，GPU 3.3min=
  **`WRITE_DECOMP_MLP_CONCENTRATED_ALIGN_HIT_KOSUB_OBS_ONLY`**）：
  184 对（token 排除 24）；A2 守恒 9.6e-5；**L39 MLP share=0.911
  强集中**（attn 头合计 ~9%）；30 个 OV 对齐命中全对蔬菜轴
  （|cos|≤0.154 vs q999 0.051，3×）但 KO 削减 0.04%/对照 −0.06%
  → 对齐纯观察级；**轴写入不经 attention OV，主体=L39 MLP**；
  A1 晚层累积 L35→L39 增 3.2×。PREREG v1→v1.1 门量纲修订
  （signed 口径），v1 伪 red=0.999 留档。INVENTORY v1_33。
  产物 tests/glm5/result/p4273_write_op_decomp/。
- **P4284** 全槽析因账本（GLM 832 句四槽全网格×40 层末列 fp32，
  采集 185s+分析 42min=**`ELEMFACT_DOMINANT_GEARS0_AXIS_DIVERGENCE`**）：
  主效应 68.8%（类词槽 k 独占 49.1%，eff_dim 2.91 低维；q 仅 1.3%）；
  交互 20.8%（ek 最大 8.77%，置换显著 E/q999 3-63× 但占比全 <10%
  → ADDITIVE_FIELD）；G-QE 命中（qe 1.52%>qk 0.98%）；残差 10.4%；
  **AXIS_DIVERGENCE：类词槽主效应 vs μ_f cos 0.077=表层效应与抽象
  类轴解耦**（映射：水果→cls/动物→dom/家电→dom 人工物，鲁棒）。
  方法登记：轴置换=交互能量精确不变量+残差块重排退化 → 全格残差
  向量重排 null（偏紧风险登记）；能量口径广播因子 bug（f64 守恒
  捕获）。INVENTORY v1_32。产物 tests/glm5/result/p4284_element_factorial/。
- **P4282/P4283** 跨模型移植 qwen3-14B（Stage A 零 GPU 库+1 前向
  census 165s=**`PORT_STAGEA_COMPLETE`**；Stage B 5 前向 704s=
  **`QPORT_FAIL`**）：库 Vsh12+Vpr36 同构提取（states_qwen14 L36）；
  qwen RMSNorm=x/rms·w（无 1+）；G_XCHECK 0.056；census 极值对
  Vsh2×乐器 rem +1.14/inj −1.10（bank≫rand 31×，近反对称）；首锚
  a0=4.9000184535980225。**GPU 盲预测 6/6 符号反转**（rem 乐器
  −1.88，ratio −1.65）=直通假设跨模型证伪；rand 28× 惰性；
  G_ANCHOR bit 复现。INVENTORY v1_31。

- **P4281** 末层 PC0 增益谱（gemma 28s；判决
  **`ENTRY_AXIS_LINEAR_GAIN`** 四门全过）：锚第 7 次+pc0rm@1.0
  与 P4278 逐位复现（repro_max=0）；gain(dose1,服装)=5.35∈窗；
  rand 特异 32×；|dm| 单调。**谱细化**：增益非 dose-常数
  （服装 −0.91/−5.99/+5.35，GPU 超线性 25×）+族不对称
  （家电 0.58 衰减 vs 服装 5.35 放大）=「5× 放大」为 dose-1
  阈值型现象；三重身份机制层补全（几何/入口因果/终态线性=
  三层属性）。INVENTORY v1_30。

- **P4280** 理论 v3.30 落盘（纯文档）：残差场传播固有轴+PC0
  三重身份（普遍几何主轴/库平面组合轴/L33 入口因果敏感轴=确证；
  读出级线性载体=否定）；P4277 85% 削减重归因=背景项主导；
  P4278 机制表述修订=入口扰动×末层非线性传播；方法学五条。
  现役=THEORY_COMPOSITION_v3.30.md。

- **P4279** 跨臂残差主轴普查（零 GPU 8s；判决
  **`AXIS_READOUT_INCONSISTENT`**[PREREG v1.1 量纲修订后；v1 门
  事实错误留档无判决]）：6 分析臂残差 top-PC 两两 |cos|≥0.8849
  （null 0.0137=65×）=传播固有轴普遍共享；锚 Vsh2/Vpr0 组合平面；
  dose0.25 留出 0.935-0.950（H1 过）；inj 六臂全正 0.86-0.98
  （H2 体制细化=分化在均向量非主轴）。**G_READ 否定线性载体**
  （残差分量移除剩余比 0.37-1.54）；P4277 85% 削减重归因=背景
  PC0 分量主导；P4278 因果机制重定位=入口扰动×末层非线性传播。
  产物：report_main/raw/pcs_all.npz+PREREG×2。INVENTORY v1_29。

- **P4278** PC0 载体 GPU 因果确证（gemma 26s；判决
  **`PC0_CARRIER_CAUSAL_CONFIRMED`** 三门全过）：双点干预前向
  forward_dual（L31 移除 Vpr1 + L33 入口移除 v）5 臂；锚 a0 dev=0
  第 6 次+remVpr1 逐位复现；Δ_服装=−7.25∈窗（预测 −5.74）；
  rand 对照 +0.21/家电 20× 特异。传播放大登记（L33 入口≠终态）。
  新机器=forward_dual；trap-A 捕获外积广播 bug。
  INVENTORY v1_28。

- **P4277** 残差背景依赖读出（零 GPU 6s；判决
  **`RESIDUAL_SINGLEDIRECTION_CARRIER`**[PREREG v1.1 修正后；
  v1 门逻辑 bug 无效判决留档]）：分解精确闭合（dose1 9 格+留出
  18 格 ≤0.031）——P4272 残余全部=残差态在签名背景上的读出；
  背景依赖为一级效应（交互 +3.05）；**PC0 单轴载体 85% 削减**
  （rand10 对照 3.82）；PC0≈Vsh2/Vpr0 组合轴，跨臂主轴共享
  （cos −0.914/0.958）=传播固有响应轴；cos_r/−i 剂量体制分化。
  trap-F 门行为 selftest 新增。产物：report_main(+v1_invalid).json。
  INVENTORY v1_27。

- **P4276** 理论 v3.29 落盘（纯文档）：方向语义矩阵级定形——
  可计算化+盲测闭环+矩阵级帧泛+移除签名非线性修正四件套并入；
  方法学五条；next 更新（Vpr1 残余/跨模型移植/载体参数级）。
  现役=THEORY_COMPOSITION_v3.29.md。

- **P4275** 侧向损伤机制（gemma 71s；判决
  **`COLLATERAL_EVEN_COMPONENT_ONLY`**+事后归属修正）：19 臂
  {rem,inj}×{Vpr3,Vsh4,Vpr1}×dose{0.25,0.5,1} 终态全采集。
  G_ANCHOR✅（a0 dev=0 第 5 次+**A0 终态逐位复现 state_dev=0**）；
  G_EVEN✅（Vpr3 非目标格偶成分 α² 律 e2=−4.18/−3.99 R²>0.93）；
  G_RES❌（残差态不承载）。**事后归属（post-hoc 声明）**：
  M_sig_rem≠−S（lse 非线性），修正后 dev_corr 8/9 格 ≤2.3
  （Vpr1×服装 +4.98 残余开放）；偶成分主体=读出 lse 曲率
  （E_prop≈0.1-0.7）；Ŝ≠census S= dose-1 值已 lse 饱和。
  **方法定案=移除预测用 pred(u,−1) 非线性机器，禁 −S**。
  产物：report_main/raw/decomp/supp.json+states_final.npz。
  INVENTORY v1_26。

- **P4274** 方向×族语义图谱全库双帧普查（零 GPU 7s；判决
  **`SIGNATURE_MATRIX_FRAME_GENERAL`** 三门全过）：54 方向（Vsh12+
  Vpr36+rand6）×3 族×cloze/disc 双帧。G_A census bit 复现
  max_dev=0；G_X 跨帧逐族 Spearman ρ=家电 0.936/乐器 0.726/
  服装 0.965（置换 null 2000 次 p≈0）；G_R disc 帧极值全为库方向
  （Vpr3×家电 −10.71/Vsh4×乐器 −8.91/Vsh4×服装 −5.49）。
  **盲预测对 Vpr3×家电 disc 帧同为 rank 1；top-3 逐族两帧镜像；
  rand |S|≤0.95 vs bank ≥4.4**=方向族掩蔽谱是方向稳定属性
  （帧泛+读出语境泛），主掩蔽对仅 3 个=掩蔽载体稀疏结构；Vpr
  尾部 k≥22 |S|<0.8=掩蔽信息集中于私有主方向头部。教训=P84 句键
  第二字段才是实体；trap-D 断言须用全新生成器。产物：
  PREREG_v1+FREEZE、report_main/raw.json。INVENTORY v1_25。

- **P4272** 盲预测 GPU 检验（gemma 38s；判决
  **`BLIND_SIGNATURE_CLOSED`**[PREREG v1.1 门常量勘误后；v1 原判
  BLIND_PRIMARY_ONLY 同步留档]）：P4271 冻结盲预测决定性命中——
  rem Vpr3 家电 **+10.74** vs pred +11.20（ratio 0.959）；预注册
  4 移除格+4 注入格符号 8/8 全对全显著（Vsh4 乐器 +3.61/0.518、
  Vpr1 家电 +5.53/0.657、Vpr1 乐器 +0.08/0.013；注入侧量级衰减
  更大 0.061-0.797）。**新观察=去掩蔽侧向损伤**：移除非目标族
  偏离 6 格全负（rem_Vpr3 乐器/服装 −7.34/−5.10 等，均值 −5.6），
  rem+inj 非反对称（和最大 −7.8）=投影置零经 L31→L33 非线性传播
  产生注入不镜像的侧向掩蔽。**门勘误**：v1「census rand 全部
  <0.36」事实错误（rand4×乐器=−0.907），G_RAND 0.5→1.0 修订登记
  （P4269 门算术先例），从同一 raw 重算无 GPU 重跑。锚 a0 bit
  dev=0 第 4 次存活。教训=门常量从冻结表逐格取值+来源断言。
  产物：PREREG_v1/v1_1+FREEZE×2、report_main/raw/supp.json。
  INVENTORY v1_24。

- **P4271** 掩蔽签名读出几何预测（零 GPU 主相+15s 采集修复；判决
  **`MASKING_SIGNATURE_READOUT_PREDICTIVE`** 四门全过）：签名=
  RMSNorm 精确复刻+7 父类 embed_tokens 行 float64 读出；注入
  pred 家电 −7.56 vs obs −8.99（0.841）；移除三族符号全对
  （+7.39/−3.33/−4.79 vs +9.97/−5.52/−6.43）；rand 42×惰性；
  普查极值=Vpr3×家电 −11.20（盲预测冻结）。事故登记：captures
  h33=L33 入口态非终态（修复采集 a0 dev=0）；pred(−v31,1)=恒等
  重注入 trap；np.delete 向量索引删所有列；bf16 shard 用 torch
  框架读。噪声底：跨行 margin std 0.017、离线读出 gap std 0.0125。
  产物：report_main/raw.json、blind_predictions.json、
  captures_final.npz。INVENTORY v1_23。

- **P4270** 理论 v3.28（纯文档）：中心新增=方向语义二分（掩蔽 vs
  载体；vsh1 对家电=掩蔽方向；掩蔽=自然读出效应；增益 mild；
  回注不可恢复=结构性）；T9 三次精化/T15 定案并入；方法学五条
  （配对背景比较/门算术单位纪律/恒等操作检查/预注册自查制度/
  跨相复现锚）。现役=THEORY_COMPOSITION_v3.28.md。

- **P4269** 回注增益扫描+维间交互（gemma 50s+supp 14s；预注册判
  **`VSH1_GAIN_UP`→门算术 bug 修正后 `VSH1_NATURAL_MASKING_ADDITIVE`**）：
  注入通道去嵌套（Q=None 可注入）；(d2)「全 span 原系数回注」=恒等
  操作（trap-A 确证）→改 pr4-bg 交互检验。自然掩蔽强确认（inj1
  elec −8.99/rest −0.04 特异）；损伤背景/完整态配对 α 比值
  1.076→1.235 平滑单调全在平窗=增益上调降级 mild；维间交互否证
  （1.196）；α*=0.25 由 M1 平凡解释=结构性不可恢复。**bug 教训**：
  slope_int 漏除 Δα=0.5（与 slope_dmg 不对称）致 ratio 虚增 2×；
  门算术须显式携带单位+进 selftest。锚 bit dev=0（跨午夜 00:04）。
  产物：report_main/raw/supp.json。INVENTORY v1_22。

- **P4268** rescue 注入闭环（gemma 17s，判决 **`RESCUE_INERT`**
  +反向结构登记）：盲预测证伪——vsh1 回注家电 12 实体逐一致翻转
  （受益 +0.5~+8.8 → 受损 −2.2~−9.8，剂量单调），rest +3.19 部分恢复；
  rescueR（标量匹配随机方向）逐实体惰性（差 0.1~0.3）=方向特异。
  线性可加性失败→通道增益上调候选（无增益控制）。damage −9.2227
  与 P4266 精确复现；同日锚 dev=0。臂：A0/damage/rescue@{.5,1}/
  rescueR；rescue 算子=h−(h@Qᵀ)Q+α(h@v31)v31（系数取投影前 h）。
  工程教训：trap-A 断言对象（rescue 增量 vs 原始 h）。INVENTORY v1_21。

- **P4267** 去掩蔽双峰+L33 缓冲定位（零 GPU，判决
  **`PARENT_SPECIFIC_x_B2_READOUT_INSENSITIVE`**，post-hoc 已声明）：
  Frame A 父类特异掩蔽（sh1@1 家电 +9.97 vs 乐器∪服装 −5.97；父类
  哑变量 R²=0.949 vs m0 0.175=A2 降级为混杂；投影杠杆否证）；
  s1p4@1 家电 +5.06 其余 −16.37=双重效应；pr12 三族均匀=私有移除
  无族选择性。Frame B 预注册跨层基口径自查发现混杂（cos(sh1_L31,
  L33)=−0.289）→补同基诊断（report_supp.json）比值 1.01-1.03=
  分量完整保留→B2 读出不敏感确证；**限定=对消性**（s1p4@L33 无效
  但 sh1@L33 −4.10）。盲预测冻结给 P4268（已证伪）。INVENTORY v1_20。
  产物：report_main/raw/supp.json。

- **P4266** GPU 行为级低秩子空间重置（gemma 64s，判决- **P4266** GPU 行为级低秩子空间重置（gemma 64s，判决
  **`SUBSPACE_RESET_BEHAVIORAL_CONFIRMED`**）：主线(b)第二步。
  装置=P4264 cloze 管线逐字复用（INJ_L 参数化 31/33）+P4265 基构造
  逐字复用（冻结 P84 态重建 Vsh/Vpr→s1p_k 正交归一）。19 臂：
  每层 s1p4@{.25,.5,1}/s1p12@1/sh1@{.5,1}/pr12@1/rand13@1+A0×2/
  dose0。五门全过：C1 因果可达（s1p4@1 dm −9.22 vs rand +0.49，
  37×）；C2 低秩（k 维非单调：s1p12 −3.21 < s1p4 −9.22=pr5-12
  部分恢复效应，与表示层 below-chance 同构）；剂量单调；D1 去掩蔽
  （sh1@1 tail12 +4.243 vs 门限 4.241=刀锋 0.002，实体双峰：
  空气炸锅 +13.9/琵琶 −6.1 等）；SFLIP 未触发。L33 行为缓冲
  （杠杆集中 L31）。三锚 bit dev=0（同日值/dose0/跨层）。
  工程教训：per_row_dir 单方向接口不能承载 k 维联合投影（tile
  循环错配，trap-E 捕获→新增 shared_Q 通道）；子群掩码维度
  实体 36 vs 提示行 252。INVENTORY v1_19。
  产物：report_main.json / report_raw.json / captures_A0.npz。

- **P4265** T 线模板私有秩谱（零 GPU，判决
  **`PRIVATE_RANK_MIXED`**）：主线(b)第一步。基=D_t 每细类 ISA−BASE
  差分→共享字段 C+私有字段 R_t；臂=ridge1/sh1..6/pr1..12/s1p1..12
  （联合 span 正交归一投影置零）。G-R0 三链锚 dev=0（P4256→P4263→
  本相）。谱：私有=主方向+结构化尾部（PR 1.42-3.26）；pr12 glm/qwen
  内部 acc 仍 1.0（冗余恢复）；**s1p12 三模型深层全 below-chance**
  （gemma L33 0.07-0.08，z −5~−7.5；qwen s1p4 已 below null=其私有
  信息集中于 ≤4 维联合 span）；sh1 移除=去掩蔽（gemma 内部 acc
  0.92/0.47/0.57→0.96/0.78/0.86）。协议可行域已入 MEMO（P4266 立项
  依据）。工程教训：键字段条件不对称（细类从 e2c 取）/组合基须正交
  归一/ridge w 双遍归一/L33 态范数 6.7e4/锚块前先落盘 raw。
  INVENTORY v1_18。

- **P4264** isa cloze 增益机制（gemma GPU 50s，判决
  **`ISA_GAIN_TAIL_ONLY`**）：P4257 登记残余关闭。12 臂
  isa{A0,loo@.2/.4/.8,tailonly,nontailonly,rand}+G{A0,loo@.4/.8}+
  H{A0,loo}；锚 G-A0/G-A1 同日 bit 级 dev=0（同日体制首次全程成立）。
  G-M1 PASS：增益定位于低 margin 重尾实体（tailonly +0.9167 vs
  nontailonly −0.3578，逐实体精确可加=full 0.5589；ρ=−0.606）。
  G-M2 FAIL：词法杠杆否证（投影 isa 4369<G 4510）、剂量非单调
  （dose 0.8 反号 −0.29）。G-M3 PASS：G@0.8=−1.48 只恶化。机制=
  受益-受损再平衡（tail12 跨帧普遍受益 G +1.99；isa 特异=受损侧轻
  −0.54 vs G −1.44）。附：P4262 T2 离群实体分词碎片化否证。
  INVENTORY v1_17。

- **P4263** gemma below-chance 机制（零 GPU，判决
  **`GENUINE_NEGATIVE_RESIDUAL`**=模板碎片化反迁移）：P4256 G-R1
  异常收口。伪影三连否证（D3 随机方向去除 acc_rand=acc_before
  零损失/D4 λ 全平面/D1 反号均匀跨 fold）；D2 重拟合方向与 pooled
  w 正交（cos 0.003-0.048）预测稳定反号；**D6 模板分解：残差中
  T1 内部 CV 0.9167-0.9444 近完美保留（方向与 pooled w 正交），
  跨模板迁移 0.153-0.458 全反号**。T15 限定（v1.16）：主方向=
  跨模板共享成分；模板私有方向额外存在；G-R1 大降=共享必要+
  私有不可迁移合并效应。复现锚=D0 vs P4256 dev 全 0。

- **P4262** qwen T2 消失机制（零 GPU，判决
  **`T2_SIGNAL_GENUINELY_WEAK`**）：P4254 登记异常收口。诊断链
  D1-D4：方差膨胀未证实（infl_layers 2<5）、千次置换 p 不塌
  （0.979/0.368/0.100）、覆盖三模板逐项相同（72 行/12 类/类内 3
  实体）；**效应量真弱=T1/T3 的 ~1/3**（T2 med 0.027-0.123 vs
  0.108-0.360）；L38 去离群实体（渔夫帽 −0.265）p=0.035 恢复=
  局部污染。复现锚=全 39 格 vs P4254 bit 级 max_dev=0。含义：
  qwen 实体级谱信号句式条件化部分成立，与类级跨句式稳健（P4156）
  分层。INVENTORY v1.15。

- **P4261** 通路干预验证（GPU 1.7min，判决
  **`PATHWAY_PARAMETER_ONLY`**）：P3991 G-J2 协议镜像，5 capture。
  shr(5659;H30)=0.0006/shr(3676;H11)=0.0027 全噪声级=参数对齐
  （P4260 发现的 gate 读伤害读出子空间）第三次确认为几何注记，
  分布式冗余图景在全部 head↔unit 对上维持。**新发现：比值型锚
  （shr）跨 4 天稳定**（0.0207 vs P3991 0.0222，dev 0.0015）——
  归一化比值消环境尺度漂移，可作跨日软锚。INVENTORY v1.14。

- **P4260** 载体剖面+级联定位（GPU 2.5min，判决
  **`5659/3676_INDEP_INJECTION_DRIVEN|7722_KO16_DAMAGE_ECHO`**）：
  4 capture（NAT/MI 位等锚零 dev+KO16_only/FGAIN 新）。**KO16-only
  分解**：7722 无注入偏离 405.6（>MI 387.4）=L4 损伤簇回声，P4258
  「MI 回声」修正为「KO16 损伤回声」；5659/3676/7361/10010 全注入
  驱动（KO16-only ≈0）。**剖面**：5659 wg_top [30,25,6,16,22]（含
  伤害读出之首 #30）、3676 [2,28,25,11,12]（含 #11）=gate 读伤害
  读出子空间（相关性级通路候选）。**设计教训**：fz 同层钳对同层
  其他单元 hh 不可见（ratio 全 1.0 平凡），同层级联检验须下游层
  capture 或 CE。INVENTORY v1.13。

- **P4259** 宽带 0.2033 重筛（GPU 9.8min+确认臂，判决
  **`WIDEBAND_NOT_IN_SPECTRUM_HEAD`**[组级]+载体候选）：FGAIN_FC4
  语境逐单元 KO MI 偏离谱 rank10-20 的 10 个未测候选
  （CAND=[3133,4620,12920,5659,808,3676,8996,10198,12608,10010]）。
  8/10 伤害方向回声（10010 −0.134/10198 −0.106/12608 −0.076/
  3133 −0.024），仅 **5659 +0.140、3676 +0.046 补偿符号**；合并臂
  Δ_all=−0.2984（addgap 0.164 强非加性）。确认臂（PREREG v1.2）：
  5659+3676 对钳 Δ_pair=0.1120=**0.2033 的 55%**（亚加性，单和
  0.1860）。筛选维度定案：「偏离幅度」废、「钳回符号」立。
  勘误：7361↔H14 干预=P3991 已收口（P4253 重复登记）。INVENTORY
  v1.12。

- **P4258** #7722 定位（GPU 5.4min，判决
  **`7722_DEVIATION_NON_COMPENSATORY`**）：P4252 core4 协议逐字
  复用，11 loss 臂+4 capture。**身份**：7722=MI capture 偏离谱
  rank2（387.4，仅次 4131）但 eo@8833 rank 4504——历史选群口径
  全部不可见（口径盲区实锤）。**归因（G-K1 FAIL）**：F7722_MI
  钳回使伤害减轻 −0.0727=伤害方向次级回声非补偿；62/1799 同判；
  宽带 0.2033「残余谱头部归属」KO 级否证（top3 贡献 ≤0）。
  **剖面**：7722 gate 主导（wg 2.30/wu 0.38）+wg_top=[29,23,4,28,25]
  独立子空间；方法校验锚=4131/7361 剖面与 P3988 冻结逐位一致；
  新细节=COMP4 中 722 与 H14 对齐最强。**锚体制**：4 锚臂 dev=0.0
  +capture 位等 0.0（P4253 同日冻结+位等锚全程成立）。G-K3 口径
  勘误登记（gc2 0.2033 vs gc3 0.2781）。INVENTORY v1.11（T6 开放域
  收窄）。

- **P4257** T9 去轴增益留出复测（GPU 分侧 ~3min，判决
  **`T9_PARTIAL_HOLDOUT`**）：disc 侧=P4104 口径 LOO 实体/LOTO 模板
  逐行方向重算，cloze 侧=P4085 口径 LOO 轴+新框架 cloze（G=`X属于G`/
  H=`人们把X归入G`，词面不相交）。**disc 留出全存活**（LOO med +5.61
  vs null≈0/LOTO +4.50/无受损子群/pos_frac 0.81）=干扰方向解释普遍
  维持；**cloze 增益=「是一种」框架特异**（新框架 −0.27/−0.67 消失）
  =条件①句式族半边触发。锚事件：12 月冻结锚跨日失效（a0 dev 1.2%），
  本相实现与今日原版 bit 级一致（a0/dm dev=0）→ 锚纪律改「当日原版
  重演重锚+同进程 bit 等价」。INVENTORY v1.10。

- **P4256** T15 词法剥离重测（GPU 18min+CPU ~50min，判决
  **`T15_SURVIVES_STRIP`**+G-R1 三模型过→改述收口）：Stage A 零 GPU
  （冻结态 T1/T2/T3 留出模板 CV+top8 正经置换 N_PERM=200）；Stage B 新剥
  离模板 T4/T5（「X，G中的一员」/「人们把X归入G」，词面与 T1-T3 不相交）
  144 句/模型捕获+fresh probe。**跨框架泛化定案**：留出轮换 3/3 模型过
  （hold_hits glm 13/6/3、qwen 13/12/5、gemma 9/5/9）+新材料 pooled acc
  ≈0.94-1.0=框架词法非探针载体。**G-C1 败**（top8 全格 0.031-0.050≪0.5）。
  **G-R1 过（PREREG v1.1，T15 第二分支）**：去除全数据探针方向后重拟合
  acc 大幅降——glm 1.00→0.73-0.86、qwen→0.74-0.80、**gemma→0.36-0.44
  （低于 chance）**=单一稠密主方向承载（坐标能量分散≠子空间分布式；与
  P4108 去 gap 无害一致，gap≠探针方向）。登记：T4 同位语框架轮换 0 hits
  三模型一致（T5 转移强 qwen 13/13）；G-D1 全 False（e64 略高于 null50）。
  G-A1 锚：qwen/glm 复现 P4111 dev=0.0、gemma 复现 P4112 topk dev=0.0028。
  **事故**：layer_battery 行循环（216 份重复记录/单层 9min）→TaskStop 中
  止修复+trap-F（两层电池必不同）永久防线；summarize rot 聚合按层→改按框
  架。教训：电池函数禁内嵌层循环；循环变量 L 双重语义（层/行）禁复用。
  产物：tests/glm5/result/p4256_t15_strip/。
- **P4255** T8 因果链移植（GPU 73min，判决 qwen `REBUILD_FAIL_GLM_ONLY`/
  gemma `SWAP_WEAK_PORT`→**`T8_REBUILD_GLM_SPECIFIC`**）：P4088/P4091 装置
  （rpos 读出位投影搬运+swap-tok+epos 实体位）移植 qwen3-14B/gemma3-4b，
  eqsuf 360 句 10 臂/模型，z 口径=P4110（null seed 4110）。**G-A1 锚逐位复
  现**（P4110 冻结 curve_z 重算 dev=0.0000，null cache npz 与锚共用）。
  qwen：swap-tok Δ=+0.324 过（镜像翻转）→rpos@L34 **−0.037 判负**（glm
  +1.079）→epos 惰性复现→「重建自足」GLM 特有。gemma：swap 阳性对照弱
  +0.051 未过（方向正确量级 ~0.02，与 gemma 实体特异小一致）→链不可测
  （P4238 装置阳性锚纪律，非机制否定）。T8 → CLOSED_WITH_REFRAME
  （INVENTORY v1.8）。trap-D2：qwen/gemma 各 1/36 实体 sorted-set<encode
  （尤克里里重复 token）→patch 范围=encode 全 span（PREREG v1 修订）。
  产物：tests/glm5/result/p4255_t8_port/（全层 r1 态 f32 npy×20+report）。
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

- **dc 内容类口径=kd[wrong]**（P4394/P4395 勘误链定案）：delta=D[wrong]
  的内容身份=行 wrong[j] 的类=kd[wrong]（P4340 kd=每行 donor 类配对；
  delta_only 命中 kd[wrong] 0.81-0.99 vs ks[wrong] 0.00-0.16）。
  **禁用 ks[wrong]**（P4391 探索脚本遗留误用曾致 P4394 v1.0 伪判决
  ESCAPE_CONTENTWIN_MEPTHRESH，已作废）。
- **口径勘误连带重标定≠gate-shopping**：v1.0 门基于错误口径标定时，
  勘误后 PREREG 重标定+判决史登记（作废→失配→定案）为规范路径；
  错误口径下的形式判决先如实记录再重标定。
- **机制「阈值」主张需 CV 预测差**（P4396 定案）：样本内 LL/AIC 并列
  +分割点跨折稳定=「描述性分割」充分证据；禁只凭样本内拟合优度主张
  真实阈值。
- **池化反差定位用 Oaxaca 三项分解**（P4391 定案工具）：成分项+非共有行
  净差项+率差项；率差（符号不对称）须报占比。
- **PREREG 门常量须与标定段数字自洽**（P4391 设计失误）：门 0.95 vs 标定
  池化 0.912 的自相矛盾——冻结前自查门<标定最优值即败的组合；矛盾发生
  时按 REPORT_STANDARD_v1 维持形式判决+登记性解读，不调门。
- **report 门值复算的端点选择用显式映射**（P4391 事故）：`'P' in 'g8'`
  恒 False 使 sumP 用错端点（dev=0.6063 伪失败）——禁字符 in 判断。
- **分解门分母口径与 PREREG 文字逐字对齐**（P4390 事故）：G_DECOMP 首跑
  分母误用 ep 组内下降得伪满分 1.0（PREREG 文字=全行端点降）——实现前
  重读 PREREG 文字。
- **round4 report 复算容差 5e-5**（P4390 trap 重演）：禁 1e-9 对 round4
  存储值。
- **bootstrap 必须成对重采 (x,y)**（P4388 事故）：只重采 x 不重采 y 使
  CI 与点估计脱钩（ρ=−0.245 vs CI[−0.08,0.09]）——相关量 bootstrap
  一律联合索引 (x[s], y[s])。
- **冻结 report 口径读源码核对**（P4388 两次撞墙）：P4380 purity=逐步
  majority 份额均值（majority 跨步可变）、hist=valid 行口径——禁按
  变量名望文生义；锚定义先读源码。
- **行级→步池化显式 tiled 数组**（P4387 两处广播错误）：156 行材料
  复制到 624 池化时先构造 dc4/amb4，禁原地混用两套索引。
- **P45.batch_prep 潜伏 bug**（P4319 命中）：`width=((mx+7)//8)*8` 在最长句
  token 数恰为 8 的倍数时 `assert mx < width` 崩溃——新材料随机命中，历史
  材料侥幸未中。修复=phase 脚本内 batch_prep_safe（`((mx+8)//8)*8`，非 8
  倍数时与冻结规则张量逐位等同）；冻结共享模块未动。新采集脚本一律用
  batch_prep_safe 或先对材料跑宽度预检。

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
