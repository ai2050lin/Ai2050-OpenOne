# C3 预注册：写入层单层分解 + 嵌入充分性（COLOUR_C3_WRITE_LAYERS_PREREG_v1）

## 0 一句话
C2 确认写入窗口 ≤B3（累计切断陡降段在层 0–3，合贡献 2.58 logit）。本轮把窗口拆开：每通道做单层切断与「全切+单层恢复」，分解 B0–B3 内逐层必要/充分贡献；同时用「物名位置全程钉死在嵌入」臂检验颜色映射是否已完全含于实体静态嵌入码（若充分，写入者=嵌入；若不充分，C4 才需做头级供体溯源）。

## 1 问题与假设
- Q1：B0–B3 内各层的单层因果贡献是多少（mlp 与 att 两通道分别）？哪些层显著必要？
- Q2：单层切断是否颜色特异（对照同层同宽随机位置切断）？
- Q3：全切-单层恢复能召回多少？各层是否「单层充分」（恢复 ≥50%）？
- Q4：单层贡献之和与联合切断是否可加（冗余 SUB-ADDITIVE / 协同 SUPER-ADDITIVE / ADDITIVE）？
- Q5（供体上限检验）：把物名位置残差全程钉死为其 token 嵌入（移除全部上游写入、保留静态码），行为保留多少？≥75% → EMB-SUFFICIENT（写入者=静态实体码）；25–75% → EMB-PARTIAL；<25% → EMB-INSUFFICIENT（写入需要注意力从上下文汇聚，C4 头级溯源）。
- 主假设：写入集中于层 0–1（首层 MLP 直接读嵌入即可查表）；备择一：写入分散于 0–3 且超可加；备择二：嵌入已充分（EMB-SUFFICIENT，早层只是放大器）；备择三：无单层信号（交互完全主导）。

## 2 材料
复用 C1/C2 同一 390 题文件（逐字节沿用 run-a14e8pwn；sha 断言）。随机对照位置集沿用 C2 的 MATERIAL_TAG（unaided-colour-c2-write-path.material.v1）→ rnd1/rnd2 与 C2 逐位相同，跨轮可比。单模型 Qwen3-14B 原始 BF16 单快照。

## 3 干预定义与臂（38）
干预 = 残差加法项置零（mlp：中间激活 a；att：o_proj 输出），位置=物名 span（或对照 rnd1/rnd2 同宽随机集）。freeze = 每层前向后把目标位置残差整体替换为 token 嵌入 x0（保留静态码、移除全部上游写入；RoPE 只作用于注意力内部，不影响残差钉死）。
- base、sham@0。
- mlp / att 各 9：cutall（层 0–3 全切）；cut1@l（只切层 l，l∈{0,1,2,3}）；res@l（切层 0–3 但恢复层 l）。
- rnd1/rnd2 × mlp/att × cut1@l（16 臂，对照）。
- emb-noun（物名位置全程钉死嵌入）、emb-rnd1（随机位置对照）。
共 1+18+16+3 = 38 臂。

## 4 终点
同 C2：全词表 KL、十一色组分 M（基线定胜出/竞争色，D15）、首 token 及类别、胜出色改变。机制剖面（存档不作硬门）：B34 G⁺/G⁵ 64 单元与前 8 头答前输出范数。判据优先级 预测>剖面>点陈述（D24）。

## 5 判据
- D_all（窗口联合必要性）：D_ch=Mb−M(ch-cutall)，整群自助 2000；过门=d≥0.20 且下界>0 且 p<0.05（期望跌幅>0，R-MET-50）；零方差退化护栏（R-MET-49）。
- D1（单层必要性）：drop1_ch(l)=Mb−M(ch-cut1@l)；BH 5% 族=8（2 通道×4 层）+方向门（d≥0.20 且下界>0）。
- Δspec（单层特异）：drop1−mean_r(drop_rnd)；BH 8 族+方向门；R-MTH-29 随机对象值。
- 恢复：gain_ch(l)=M(ch-res@l)−M(ch-cutall)；recall=gain_mean/D_ch_mean；recall≥0.5 记「单层充分」。
- 可加性：A=Σ_l drop1_l − drop_all（逐行）；整群自助；lo>0→SUB-ADDITIVE（冗余），hi<0→SUPER-ADDITIVE（协同），否则 ADDITIVE。
- EMB：retained=mean M(emb-noun)/mean Mb；≥0.75 EMB-SUFFICIENT / ≥0.25 EMB-PARTIAL / <0.25 EMB-INSUFFICIENT；对照 emb-rnd1 须无显著跌幅（bootstat d≥0.20 且下界>0 → PIN-NOT-SPECIFIC）。
- 全零护栏：两通道 cutall 均不过 → NO-WRITE-SIGNAL 入排除集（附 MDE，D19/D23）。所有判据在退化输入有定义（R-MET-49）。

## 6 判决树
1 技术门未过 → TECH-FAIL。2 两通道 cutall 均不过 → NO-WRITE-SIGNAL。3 否则 verdict = {EMB-SUFFICIENT|EMB-PARTIAL|EMB-INSUFFICIENT} {PIN-SPECIFIC|PIN-NOT-SPECIFIC} {SUB-ADDITIVE|ADDITIVE|SUPER-ADDITIVE} {LAYER-UNRESOLVED|MLP:{…}/ATT:{…}} {COLOUR-SPECIFIC|NOT-COLOUR-SPECIFIC}。判决后不调阈值；修订仅预注册追加 §10。

## 7 技术门与接线门
390/390 基线逐值锚；末包重复前向逐位相等；sham KL≤0.02；臂族接线自检：|cutall−res@0| 与 |emb-noun−base| 的 logits 最大差均 >0（恢复/钉死必须真实改变前向）。冻结后脚本 sha 不变；排练+smoke 先行，projected < CAP/2。

## 8 功效与预算
n=195 物体整群配对自助（同 C2，d=0.20 功效 0.993）；MDE 随协议报告。GPU 预算 5400 s；38 臂 ≈ 1.27×C2 每包成本，projected ≈1300 s。

## 9 排除集条款与边界
- NO-WRITE-SIGNAL 只否定「层 0–3 单层与联合切断经残差加法项」，不否定嵌入直通（另由 emb-nomb 判）或层间交互完全主导情形。
- freeze 把上下文对物名的注意力写入也一并抹除——EMB-INSUFFICIENT 的读法是「静态嵌入不够，需要上下文汇聚」，不区分 MLP 局部写入与注意力汇聚（C4 头级溯源）。
- 恢复臂的 recall 是窗口内相对量，非全局充分性；单层贡献分解在层间交互下只给一阶近似。
- E 集：若 EMB-SUFFICIENT 成立，「写入端需要上下文汇聚」子空间记排除（+1）；本轮无候选排除则记 NULL。

## 10 追加修订
（预留）
