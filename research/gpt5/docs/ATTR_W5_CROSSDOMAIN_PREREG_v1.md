# W5 预注册：跨域判决——同物体颜色（表）与重量/尺寸（轴）共存性（ATTR_W5_CROSSDOMAIN_PREREG_v1）

> 编号说明：W3 已被 Phase 3784（幅度轴跨模型 Qwen3-4B）占用；W4 已被 qwen14 第三模型点运行（unaided_wgt_xmodel_qwen14_v1，脚本头 Step W4）占用；本方案顺延为 W5。脚本 `tests/gpt5/unaided_attr_w5_crossdomain.py`。

## 0 一句话
三档属性结构预言：离散封闭集走「方向表+指针」、连续量走「幅度轴+标量」，且两套基共存于同一残差流、寻址机制共用。本轮在 GLM4-9B（颜色线 GLM 复刻与 W 线轴均已在场的唯一模型）上对**同一批物体**做双向交叉干预：颜色方向偏移应不动重量轴、轴偏移应不动颜色表，联合施加应近可加。成立 → INDEPENDENT-DUAL-BASIS（多基共存）；显著串扰 → CROSS-TALK；联合 < 可加 → INTERFERENCE（竞争带宽）。

## 1 问题与假设
- Q1（域内阳性对照）：颜色方向偏移能否翻转颜色答案（GLM 复刻已知可，复测作锚）；轴 ±2σ 偏移能否过 W2b 三判据（复测作锚）。
- Q2（主判·交叉零效应）：颜色偏移后重量/尺寸行为与轴投影是否不动？轴偏移后颜色行为与十一色投影是否不动？
- Q3（联合）：双偏移联合施加，行为与投影是否 ≈ 各自单独效应之和（INTERACTION 项 ≈ 0）？
- Q4（深度报告）：颜色读出窗 L24/23 与轴注入峰 L24 同深度区——交叉效应若存在，是否集中在同深度？（报告级，D25 全层打印）
- 主假设 H-独立：两基近正交共存，交叉零效应 + 联合可加。备择一 H-共享：部分子空间共享 → CROSS-TALK（交叉效应方向一致）。备择二 H-竞争：同带宽竞争 → INTERFERENCE（联合 < 可加）。

## 2 材料
W 线 40 名词中筛「双属性齐备」子集：有明确常识颜色（十一色表 argmax 一致）且在 W 线尺寸/重量序中非中位（高低档各取，目标 n≥30；不足 30 则按序补邻词并冻结名单）。MATERIAL_TAG = `unaided-attr-w5-crossdomain.material.v1`，case_id 与 W 线/颜色线全隔离，SEED 冻结。
- 颜色题：`Q: What color is a/an {noun}?\nA: A/An {noun} is`（沿用颜色线 GLM 复刻格式）；
- 属性题：`Q: Is a/an {noun} {w1} or {w2}?\nA: {Art} {noun} is`（W 线 A 档，强制二选一计分 R-MET-50）。
方向资产：GLM 十一色方向表（颜色线 GLM 复刻冻结资产）+ W 线幅度轴 d_l/σ_l（W1 冻结，size L20 系 / weight 系）。tokenizer roundtrip 全集校验。

## 3 干预定义与臂（14）
干预 = 末位/物名位置残差进入第 l 层前加 delta = α·方向（单位 σ，沿用 W2b 注入配方）。
- base-colour、base-weight（行为锚）。
- 域内阳性（各 2 臂）：col-offset@L1（+1σ 颜色方向@物名写入窗）；axis-offset@L24（±2σ 各一帧，W2b 靶定层）。
- 交叉主判（4 臂）：col-offset@L1 → 读 weight 行为+轴投影；axis-offset@L24 → 读 colour 行为+十一色投影；两方向各配 rand 方向对照（2 臂）。
- 联合（2 臂）：col@L1 + axis@L24 同施；rand 双向对照（1 臂）。
- 深度扫描（报告级，3 臂）：col-offset@L24（跨深度对照）、axis-offset@L8（weight 读出峰）、sham@0。
共 2+2+4+3+3+... 计 14 臂 × 40 行 ≈ 560 行有效前向。臂字段显式 + 臂差异断言（R-MTH-37）。

## 4 终点
行为：颜色十一色组分 M / 属性强制二选一 acc 与 Δgap（W 线口径）。投影：物名/答前位置十一色投影、轴投影（逐层，D25 全打印）。判据优先级 预测>剖面>点陈述（D24）。

## 5 判据
- 域内锚（须过，否则域内失败优先判 INTRA-FAIL）：col-offset 翻转率 ≥0.30（rand null 对照）；axis-offset T1 rho≥0.80 ∧ T2 Δgap≥max(0.30, 3×rand) ∧ T3 flip≥0.30（W2b 门逐字）。
- 交叉零效应主门：col→weight 行为 flip 与投影 Δ ≤ rand-null 95 分位；axis→colour 同口径（BOOT 2000，整群配对）。两项同时过 → ZERO-CROSS。
- 联合可加门：INTERACTION = M_joint − (M_col-alone + M_axis-alone − M_base)，|INT| ≤ rand-null 95 分位 → ADDITIVE；INT 显著负 → INTERFERENCE；显著正 → SUPER-ADDITIVE。
- 合并判词：INDEPENDENT-DUAL-BASIS = 域内双锚过 ∧ ZERO-CROSS ∧ ADDITIVE；CROSS-TALK = 交叉效应显著且方向一致；INTERFERENCE = INT 显著负；INTRA-FAIL = 域内锚未过（技术性优先复核）。
- 全零护栏：域内锚双双不过 → 记 NULL + MDE，禁同子空间再开前核对家族预算（D12：本子空间第 1/3 轮）。

## 6 判决树
1 技术门未过 → TECH-FAIL。2 域内锚未过 → INTRA-FAIL。3 否则 verdict = {INDEPENDENT-DUAL-BASIS|CROSS-TALK|INTERFERENCE|MIXED} × {SAME-DEPTH(交叉效应集中 L24)|DEPTH-DISSOCIATED}。判决后不调阈值；修订仅 §10 追加。

## 7 技术门
roundtrip 全集逐位；base 与 repeat 批逐位相等；sham KL≤0.02；臂族接线自检（域内偏移必须真实改变前向，logits 最大差 >0）；analyse 按 case_id 重排（R-MTH-38）。冻结后脚本 sha 不变；排练+smoke 先行，projected < CAP/2。

## 8 功效与预算
n≥30 物体整群配对自助，d=0.20 功效≈0.96（MDE 随协议报告，D23）。GLM4-9B BF16 单快照（新引擎 kv_bf_glm9 既有），GPU 预算 1800 s（R-MTH-40 排练实测定标，超 1.3× 重冻结）。同机一次一个模型（规则 13）。

## 9 排除集条款与边界
- INDEPENDENT-DUAL-BASIS 成立 → 「多基共存、寻址共用」入正账（E 集 +1）；CROSS-TALK/INTERFERENCE 如实记录分歧，禁把"近正交"写成定理（D10：本轮为 E2 线索级）。
- 干预只作用于注入点下游：col@L1 与 axis@L24 深度不同，交叉零效应的读法含"注入层不同"这一非对称性；同深度交叉臂（col@L24）作对冲，仅报告级。
- 颜色方向表与轴方向均来自各自冻结资产，方向质量锚（域内可分性）先验检查未过则停（过门条款 §1）。
- E 集：INTERFERENCE 成立 → 「同位双属性无干扰」子空间记排除候选（+1 待复核）；无候选排除则记 NULL。

## 10 追加修订

### §10-1 2026-12-06 冻结前臂表具体化（14→21）
实现按 C3 并行臂布局落实为 **21 臂 × 280 行**（脚本 `tests/gpt5/unaided_attr_w5_crossdomain.py` arm_specs()），与 §3 草案对应关系：
- 锚 2：`base`、`sham@0`。
- 域内阳性 4：`col±2@L0`（颜色方向 ±2σ @物名 span，嵌入层 L0=COL_LAYER）＋ `axis±1/±2@L23`（末位，AXIS_LAYER=23，W2b 剂量曲线 4 点；草案 ±2 两臂扩为剂量 4 臂）。
- 随机对照 6：`colrand±2@L0`（方向种子 sha256(RAND_SEED_TAG)，R-MET-47/51）＋ `axisrand{0,1}±2@L23`。
- 交叉主判 4：`axiscross±2@L0`（轴方向注入颜色行）＋ `colcross±2@L23`（颜色方向注入属性行）。
- 深度对照 2：`cold24+2@L23`（颜色方向@轴层）、`axisL8+2@L7`（轴方向@读出报告层 AXIS_REPORT_LAYER=7）。
- 联合 1：`joint`（col+2σ@L0 + axis+2σ@L23 同施）＋ rand 双向对照由 axisrand 覆盖。
注入配方：颜色 delta 用 e3e 配方 unit(embed[rival]−embed[win]) 逐行方向（σ 取 base L0 物名投影 std）；轴 delta 用 W1 冻结 d_l/σ_l。行 3 档：colour 40 / attr 160 / B 80；held-out=偶数序位（D17）。终点、判决树（INDEPENDENT-DUAL-BASIS / CROSS-TALK / INTERFERENCE / MIXED）、阈值均不变。

### §10-2 2026-12-06 冻结后代码审查修复（重冻）
- 删除被覆盖的第一个 delta_ctx 定义（同名双定义，前者为草稿死代码）。
- axiscross 注入修复：原 `axes[q['attr']]` 对颜色行（attr='colour'）会 KeyError；且原用 sigma_col 缩放轴向（欠尺度，偏袒"零效应"判决）。改为 size 轴方向 @arm['layer'] 并按该层轴 σ 缩放（颜色行无 attr 字段，取 size 轴为代表，已在本节记录）。
- 注入施加修复：`x+dl[None,None,:]` 广播形状错误（dl 为 (n,H)，正确为按行注入）。改为 dFull[:n]=dl 后 `where(nspan,x+dFull[:,None,:])`；attr 末位注入改 `x[:n,-1:]+dl[:,None,:]`。
- 修复不改变材料、臂、终点与阈值；selftest 3 场景判决不变，重新冻结。

### §10-3 2026-12-06 smoke 发现的 B 收集趟修复（重冻）
- smoke 首包即崩：B 收集趟误用计分路径的 out['info']（B 趟 run_packet 返回 res-only dict，无 info）。修复：B 趟记录极简技术行（band/rows/seconds），summary 的 repeat/sham 聚合改为按键存在性过滤。
- 二次崩点预防性修复：smoke 原取 2 个 B 包（24 行 < 2×N_OBJECTS=80）→ axes 断言必挂。修复：B 收集趟在 smoke 与全量统一遍历全部 B 包（80 行）且仅跑 base 臂（res 只取 states[0]，原实现 21 臂全跑为纯浪费；与 colour base 趟同款）。axes 构建两种模式同口径。
- selftest 3 场景判决不变，重新冻结。

### §10-4 2026-12-06 smoke 二次发现：建轴行序对齐修复（重冻）
- build_axes 的 fams 原经 _bandB_fams() 按题库文件序取，而 RES 行按 sorted(case_id) 序堆叠——实测 B 带文件序≠case_id 序（80 行全错位），rank 标签与残差行不对应，轴方向会整体失效（selftest 合成数据恰为同序故未触发）。修复：build_axes 改显式 fams 参数，调用点用 case_row[case_id] 按 b_order 生成严格对齐的 fams；删除 _bandB_fams。selftest 3 场景判决不变，重新冻结。

### §10-5 2026-12-06 smoke 三次发现：单臂趟的 sham 门越界修复（重冻）
- colour base 趟（run_packet 仅传 ['base'] 一臂）在 info 构建处无条件取 KL[1] → 越界。修复：len(lg)>1 才算 sham_max_kl，单臂趟记 0（该值在 base 趟无消费者）。family_max_abs 原有 names.index 非空守卫，不受影响。selftest 3 场景判决不变，重新冻结。

### §10-6 2026-12-06 smoke 四次发现：sigma_col 布尔索引修复（重冻）
- sigma_col 计算处 `xb[:,ns]`（ns 为 (B,WIDTH) 布尔掩码）在 torch 下形状不匹配（与 C5 §10-2 同族教训：布尔/混合索引语义与 numpy 不同）。修复：每行恰一个 True → argmax 取位置 + arange 配对索引 → (B,H)。sigma_col 数值口径不变（同一名词位置）。selftest 判决不变，重新冻结。

### §10-7 2026-12-06 smoke 五次发现：sigma_col 行对齐修复（重冻）
- projs 与 dvec 行对齐错误：st 含 padding 行（BATCH 行）而 dvec 按真实行序（smoke 包仅 4 真实行）；且 pi*BATCH 偏移假设前序包全满。修复：偏移量 roff 累进 + st 截取前 nr 个真实行（padding 在尾部）。sigma_col 数值口径不变（真实行、同名词位置）。selftest 判决不变，重新冻结。

### §10-8 2026-12-06 排练分析行集修复（重冻）
- rehearsal 把全量题库传给 analyse，而排练 scan-raw 仅含排练子集（40 行非 B）→ order.index 越界（与 C5 §10-5 同族）。修复：排练行集=scan-raw 实际 case_ids 且非 B；launch 分析口径不变（全量非 B 行）。selftest 3 场景判决不变，重新冻结。

### §10-9 2026-12-06 排练零分布退化守卫（重冻）
- 排练 40 行薄子集下 colcross 交叉分析的零分布 dgx_r 为空 → quantile 崩。修复：零分布退化（空/非有限/全零）时，smoke/rehearsal 模式该子检验 vacuous（接线门不因数据薄挂）；正式 launch 模式退化=该子检验判 False（D6：自带备择必须有效，不静默放行）。正常路径阈值与判决树不变。selftest 3 场景判决不变，重新冻结。

### §10-10 2026-12-06 序列化器非有限值守卫（重冻）
- 排练薄数据下 availability.attr_acc 出现 0/0=NaN → conclusion.json 落盘崩。修复：J() 对非有限浮点（NaN/inf）输出 null（D19 缺测不折算），不在数值层伪装。availability 判决语义不变。selftest 3 场景判决不变，重新冻结。

### §10-11 2026-12-06 launch 门挂出的两处修复（重冻）
- smoke/rehearsal 计分包选择原取 non-B 前 4 包=全为 colour 包（colour 40 行恰好占满 4 包）→ attr 包从未进排练，axis 家族接线检验 family_max_abs.axis 恒 0，launch 门必然拒绝。修复：改为 colour 2 包 + attr 2 包，两带接线都受检。
- colcross 臂（attr 行注入颜色方向）在 delta_ctx 中对 attr 行调用 cb_rows.index(q) 会 ValueError（attr 行不在 colour 行表）。修复：确定性取 dvec[i % len(dvec)]（i=行内序）。零效应检验语义不受方向选择影响（任意单位颜色差方向）。selftest 3 场景判决不变，重新冻结；smoke/rehearsal 因包选择变更重跑。
