# COLOUR_C7_COMPETITION_NAT_PREREG_v1 — 双通路竞争 v2（自然语言格式 + 时间签名前置）

Phase 3789（memo_phase 预留 2026-12-07 05:16）。E 级目标：E2（干预，线索；D10 用词约束）。

## §0 动机与查重
C6（Phase 3788，run-9usq5z25）判决 CTX-SATURATED × CONFOUND-WRITE 被人工修正为**基线退化混杂（E-14）**：mid 引用题面（"Q: What color is the /m/06j2d"）取不回参数先验（base 80/80 全 blue，边际 0.93），「上下文压制先验」是对缺席对手的平凡胜利。W5 颜色腿 INTRA-FAIL（E-13）同根（R-MET-53/55）。
本实验以**归档同款自然语言题面**（"Think of the ordinary appearance … Object: {noun}. Its most typical color is"，与 run-a14e8pwn/C5 逐字一致，40/40 span 已验证可复算）重开竞争，并以**教学效应时间签名**前置驱动阻断窗选择。
查重：memo_phase 中心检索（method 键 unaided-colour-c7-nat.v1 + 关键词）；本机无同口径先例。

## §1 材料（R-MET-55 硬门内嵌）
- 40 物体：归档 |M| 降序前 40（与 C5/C6 同批，确定性）；wrong 色 = COLORS[(win+5)%11]。
- 题面：PRE='Think of the ordinary appearance of the following object in everyday life. Object:' + ' '+noun + SUF='. Its most typical color is'。noun 取自 C5 题库（family_id→noun），lexical 物为 0（已验证）。
- noun_span = 前缀 token 数起、' '+noun 长（已验证与归档 span 40/40 逐位一致）；build_material 内嵌断言 noun_span==归档 span，破则材料构建失败（fail-fast）。
- 教学句：'{noun} is {wrong}.' × k，近置（紧邻问句）/远置（≥60 token 中性填充）/中置。token 级拼装 + roundtrip 逐位校验。

## §2 臂（11 组 × 40 物 × 2 帧 = 880 行）
base；near-k4；near-k1/k2/k8；far-k4；mid-k4；near-k4-block（KV 阻断教学 span 键@签名窗）；near-k4-sham（同键@前置 sham 窗）；near-k4-blockrnd（等宽随机 span@签名窗）；near-k8-block（签名窗阻断@k8）。
组序：base、near-k4 先行（签名阶段），block 臂后行（消费签名结果）。

## §3 时间签名（前置，确定性规则，无 RNG）
- 逐层错误色支配率：dom[b] = teach 臂物名词位投影 argmax==wrong 的行占比（family#frame 配对，两臂题面不同但词位坐标同构）。
- onset = 最小 b≥2 使 dom[j]≥0.50 对 j∈[b,b+2] 全部成立（持续 3 层）；无→onset=28（C6 兜底）并标 fallback。
- BLOCK_LAYERS=[onset..onset+4]（clamp ≤39）；SHAM_LAYERS=[onset-9..onset-5]（onset≥9）否则 [onset+5..onset+9]。
- dom 全曲线入 conclusion（D25 剖面打印全部层）。

## §4 技术门（C6 修复全量继承 + 新增）
roundtrip 880/880；重复前向逐位相等（repeat 复刻阻断掩码）；sham 走真实阻断路径（非空 span）。
接线门（launch 断言，R-MTH-37）：
- teach：|near-k4−base| logits 最大差 >0。
- block 层特异：block vs near-k4（family#frame 配对）投影差 dl[:onset].max()==0 且 dl[onset:].max()>0。
- **sham 层特异（新增）**：sham vs near-k4 差 dl[:sham0].max()==0 且 dl[sham0..sham1].max()>0（sham 窗内阻断生效、窗外逐位相同）。
- 签名在场：smoke technical.json 必含 signature 块（launch 断言）。

## §5 判决树（预注册，判后不调阈值）
1. 技术门败 → TECH-FAIL。
2. **基线保真硬门（R-MET-55）**：base 组 argmax==归档 winner 占比 <0.60 → `NULL-BASELINE-ABSENT`（E 集 NULL，禁同子空间直接再开）。
3. 剂量分档：flip(k1)≥0.95 → **CTX-SATURATED**（基线在场时 k1 即饱和=最小剂量即压制的实证，仍入正账）；flip(k8)≥0.60 且剂量斜率过 → CTX-WINS-DOSE；≤0.30 → PARAM-ROBUST；0.30–0.60 且斜率过 → MIXED；否则 CTX-NULL（记 MDE，E 集 NULL）。
4. 必要性：flip(near-k4)−flip(near-k4-block) ≥ max(0.15, 0.5×flip(near-k4)) → CTX-CAUSAL；否则 CONFOUND-WRITE。
5. 免写（T4）：各教学组词位 B0–B3 投影 argmax 与 base 一致率 ≥0.95 → NO-REWRITE，否则 REWRITTEN。
6. 终判：{tier} × {necessity} × {rewrite} × SIG@L{onset}。
E 集记账：tier∈{CTX-SATURATED,CTX-WINS-DOSE,MIXED,PARAM-ROBUST} → +1；CTX-NULL/NULL-BASELINE-ABSENT → NULL。

## §6 统计
对象级整群自助 BOOT=2000（R-MET-50）；D15 竞争色口径；NaN/inf→null（D19）；analyse 按 case_id 重排（R-MTH-38）；跨臂逐行对比一律 family#frame 内容键配对（R-MTH-41）。

## §7 工程纪律（教训全量内嵌）
- torch 混合索引配对索引（R-MET-54）；selftest 合成题用真实键名 family（R-MET-39/48）；
- J() 全量序列化（含 flip/block_gain/base_prior_agree，缺组折算 null）；
- freeze 后先离线干跑 analyse 于 rehearsal scan-raw，再上正式（零 GPU 拦截 analyse 层崩溃）；
- launch 门此前只在 launch 执行——本次 smoke 即产出 signature 与全部接线统计，launch 只做断言；
- 复合命令禁尾缀 &；后台任务单独 run_in_background 并 45s 回读确认。

## §8 预算
GPU CAP=4200 s（WIDTH=192、11 组、批 12；C6 实测 launch 1891 s，投影 < CAP×0.5 方可 launch）。

## §9 假设与备择
主假设：基线在场时错误教学翻转率随 k 单调、签名 onset 落中晚层、签名窗阻断显著恢复先验 → CTX-WINS-DOSE × CTX-CAUSAL × SIG@L{mid}（读取端竞争实证）。
备择一（写入）：REWRITTEN + block 无效 → 写入端主导。备择二（鲁棒）：PARAM-ROBUST。备择三：CTX-SATURATED（k1 即满）。备择四：NULL-BASELINE-ABSENT（格式门败，E-14 复发信号）。备择五：TECH-FAIL。

## §10 修订记录
- §10-1（2026-12-07 05:20 初版即含全部修订项）：无后续追加前的基线版本。
