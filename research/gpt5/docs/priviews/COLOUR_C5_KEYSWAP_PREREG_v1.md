# C5 预注册：嵌入键值交换——路由以嵌入身份为键的因果检验（COLOUR_C5_KEYSWAP_PREREG_v1）

## 0 一句话
双通路寻址模型预言 s_param 以嵌入行 e_x 为键（门控输入 z 含身份坐标）。本轮做最硬的一击：在**仅输入嵌入表**（lm_head 不动）把物名 token 的嵌入行替换为配对物体的行，预测早层写入的颜色指针跟着键走。若成立 → KEY-FOLLOWS-SWAP（路由键=嵌入身份）；若早层投影不动、只有晚层行为漂移 → 键在别处（KEY-LATE）；若全链不动 → KEY-STATIC（指针与嵌入行无关，键来自 token 文本的晚层重推导）。

## 1 问题与假设
- Q1（主判）：换键后，物名位置 B0–B3 的十一色方向投影 argmax 是否翻转为配对物体的颜色？（写入端时间签名：Δ投影 onset ≤B3）
- Q2：行为端 M 是否向配对颜色移动（整群自助 d≥0.20 且下界>0）？
- Q3（特异性）：同色配对交换应无行为变化；随机键交换的翻转率应与差色交换同族（键决定，不是"被扰动"）。
- Q4（计算性）：换键 + 切断 B0–B3 双通道写入， transferred 颜色应消失——证明指针是早层从键**算出来的**，不是嵌入直通。
- 主假设 H-key：s_param 尖峰 = f(e_x)，换键即换指针。备择一 H-late：键在晚层注意力对 token 文本的读出（换键只动行为不动早层投影）。备择二 H-static：指针与嵌入行无关。

## 2 材料
从 C1/C2 的 195 物体集选配对（MATERIAL_TAG = `unaided-colour-c5-keyswap.material.v1`，case_id 与 C 线前序隔离，SEED 在协议冻结）：
- diff 集 40 对：基线胜出色不同（十一色表上 argmax 不同）且基线 |M|≥2.0；
- same 集 20 对：基线胜出色相同、|M|≥2.0；
- rnd 集 40 行：键替换为确定性伪随机物体行（种子与材料解耦，R-MET-47/51）。
题目文本与问法沿用 C2 390 题格式，仅物名替换为配对行所属物体时**文本仍显示原物名**（关键：模型看见"草莓"，键是"柠檬"——行为若答"黄"，只能来自键，不可能来自文本先验）。tokenizer roundtrip 全集校验。

## 3 干预定义与臂（9）
干预 = embedding lookup 钩子：物名 token 的输入嵌入行整体替换为配对物体行（**仅 input embedding；lm_head 行不动**，输出色词表不变，隔离输入键效应）。位置=物名 span 首token（嵌入按 token 定义，span 内其余 token 不动）。
- base；sham@0。
- swap-diff（40 对，双向各一帧 = 80 行）。
- swap-same（20 对 = 40 行）。
- swap-rnd（40 行）。
- swap-diff + cutwrite（B0–B3 mlp+att 双通道累计切断叠加在换键之上，80 行）——检验计算性。
- swap-diff@lmhead-only 对照（只换 lm_head 行不换输入嵌入，20 行）：预测无效应，排除输出端混杂。
- rnd-token-text 对照（文本换、键不换：把题里物名文本换成配对词但嵌入查原物名行——tokenizer 按 token id 查表，此臂=自然前向的镜像，仅作报告级）。
共 1+1+80+40+40+80+20 = 262 行有效前向，臂字段显式 + 臂差异断言（R-MTH-37）。

## 4 终点
主判：物名位置逐层十一色投影 argmax（B0–B3 逐层 + 全层打印 D25）。行为：十一色组分 M（基线定胜出/竞争色，D15）、首 token、答案翻转率（answer=配对色）。机制剖面（报告级）：B28–B32 读出投影、B34 G⁺ 系数方向。判据优先级 预测>剖面>点陈述（D24）。

## 5 判据
- KEY-FOLLOWS-SWAP 主门（须三条同时）：
  - T1 写入端：swap-diff 在 B3 处投影 argmax 翻转为配对色的行占比 ≥0.60（置换检验 p<0.05，BOOT 2000）；rnd-key 同口径报告（预期同族）。
  - T2 行为端：swap-diff 行为翻转率（首 token=配对色）≥0.40，且 vs same 对照 d≥0.20 下界>0。
  - T3 时间签名：Δ投影 onset ≤B3（逐层打印，首过显著层记录）。
- KEY-LATE：T1 不过 ∧ T2 过（行为动、早层不动）。
- KEY-STATIC：T1、T2 均不过（M 变化 vs sham 不可区分）。
- 计算性副门：swap-diff+cutwrite 行为翻转率 ≤0.15（cut 掉写入后 transferred 颜色消失）→ COMPUTED-PTR；否则 EMB-DIRECT（嵌入直通，与 C3 嵌入钉死 4.7% 冲突时如实报告并触发 §10 修订）。
- 对照门：swap-same 行为变化 vs base 不可区分（d<0.20）；lmhead-only 无效应；sham KL≤0.02。
- 全零护栏：T1/T2 均不过时给 MDE（D19/D23），判词降为 KEY-STATIC 而非"证伪双通路"（只否定键=嵌入这一形态）。

## 6 判决树
1 技术门未过 → TECH-FAIL。2 依 §5 顺序判 {KEY-FOLLOWS-SWAP|KEY-LATE|KEY-STATIC} × {COMPUTED-PTR|EMB-DIRECT|N/A} × {SPECIFIC(对照全过)|CONFOUNDED(任一对照破)}。判决后不调阈值；修订仅预注册追加 §10。

## 7 技术门
390 题格式基线与 C2 归档逐值锚（同物名行）；配对行替换后 base 复算 262/262 逐位 repeat；sham KL≤0.02；臂族接线自检：|swap-diff−base| 与 |cutwrite 叠加−swap-diff| 的 logits 最大差均 >0（换键与切断必须真实改变前向）。冻结后脚本 sha 不变；排练+smoke 先行，projected < CAP/2。

## 8 功效与预算
n=40 对整群配对自助，d=0.20 功效≈0.97（协议报 MDE，D23）。GPU 预算 1200 s（262 行 × 9 臂布局单价按 C2 实测折算，R-MTH-40 排练实测定标，超 1.3× 重冻结）。Qwen3-14B 原始 BF16 单快照，同机一次一个模型（规则 13）。

## 9 排除集条款与边界
- 本轮只检验「键=输入嵌入行」这一键形态。KEY-STATIC 只否定该形态，不否定双通路寻址（键可能在门控输入的其他坐标或晚层供体）。
- 换键同时改变词义身份的全部下游（中间层一切计算），行为端读数是"整键"效应；写入端 T1+时间签名是定位键作用层的主要手段。
- 同 token 多义/多 token 物名按 C2 span 口径，首 token 主判、全 span 报告。
- E 集：KEY-FOLLOWS-SWAP 成立 → 「路由键=嵌入行」入正账（E 集 +1）；KEY-STATIC → 记 NULL 并禁同子空间（嵌入键）再开（D12 家族预算：本子空间第 1/3 轮）。

## 10 追加修订

### §10-1 2026-12-06 臂表具体化（冻结前）
- 臂数由草案 9 收敛为 **7**：`base / sham@0 / swap-diff / swap-same / swap-rnd / swapdiff-cutwrite / swap-diff-lmhead`（脚本 `tests/gpt5/unaided_colour_c5_keyswap.py` arm_specs()）。原草案中「rnd-token-text」对照臂并入 swap-rnd（随机伙伴 token 换键），不再单列文本改写臂；lmhead 臂只保留 diff 方向（same/rnd 方向对 lmhead-only 门无增量信息）。
- 行数：全 390 行（262 名词首序 + 128 补充对）× 7 臂并行；每臂布局单价按 C2 实测折算，总预算维持 §8 的 1200 s 量级（排练实测定标，R-MTH-40）。
- 其余终点、判决树、技术门不变；本修订只落实 §3 臂表，不触碰阈值。

### §10-2 2026-12-06 冻结后 smoke 发现的逐行取位 bug 修复（重冻）
- smoke 首跑即崩：passA 残差收集用了 `xb.index_select(1, first)`（first 为每行名词首 token 位置 (n,)），index_select 语义是「每行选同一组索引」，产出 (n,n,H) 而非 (n,H)，包间拼接 (12 vs 2) 报错。
- 第一次修法（混合切片+张量索引 `xb[:n, first[:n]]`）**仍然错误**：torch 与 numpy 语义不同，混合索引在 torch 下产出 (n,n,H)（最小复实证：x[:3, i(1-D)] → (3,3,7)）。最终修法为配对索引 `xb[torch.arange(n), first[:n]]` → (n,H)，passA 收集与 passB 投影两处均已改。
- 该修复属实现缺陷修正，不改变材料、臂、终点与阈值；修复后重过 selftest（4 场景判决不变）并重新冻结。C6 同型一处一并修复（其正式运行未启动）。

### §10-3 2026-12-06 正式 smoke 发现的方向构建越界修复（重冻）
- 正式 smoke 在 passA 后崩：build_dirs 用全量题库 family 序列构建颜色行索引，而 smoke 模式 RES 仅含被选 packet 的行子集 → 索引越界（102 ≥ 36）。修复：build_dirs 改收 pass A 实际行列表（与 RES 行序严格一致，real==len(rows) 恒成立断言在 packets 内），smoke 与全量运行共用同一口径。属实现缺陷修正，不改变材料、臂、终点与阈值；selftest 4 场景判决不变，重新冻结。

### §10-4 2026-12-06 smoke 二次发现的 lmhead 行界修复（重冻）
- passB lmhead 臂交换循环误用 enumerate(padded)（含 padding 行）索引只有 n 行的真实 logits（lx=(n,V)），smoke 小包（n=2<padded=3）即越界。修复为 padded[:n]。padding 行本就复刻末真实行且不参与计分，无语义影响。selftest 4 场景判决不变，重新冻结。

### §10-5 2026-12-06 排练分析行集修复（重冻）
- rehearsal 把全量题库传给 analyse，而排练 scan-raw 仅含排练 packet 行 → case_id 越界。修复：排练分析行集=scan-raw 实际 case_ids（question-file 顺序不变）。排练是接线门，此修正不触及全量 launch 分析口径（launch 行集=全部 390 行）。selftest 不变，重新冻结。

### §10-6 2026-12-06 排练分析压缩索引双修（重冻）
- T1 置换检验与 MDE 统计均把「原始行号」当作「diff 压缩子集行号」使用（rows_by_obj/ddraws 索引 pr1/beh_ind），diff 行与 same 行交错时越界或读错行；selftest 合成数据 diff 行恰在前段故未触发。修复：comp=arange(len(dpos)) 压缩坐标统一两处。帧邻接性实证（195/195），排练 36 行=18 完整物体×2 帧，两帧断言保持。selftest 判决不变，重新冻结。

### §10-7 2026-12-06 排练发现的 same 对照语义修正与排练技术门口径（重冻）
- **same 对照语义修正**：冻结文本「same 对照翻转率 ≤0.20」中，same 对的配对色=自身色，「翻转率按配对色」口径平凡恒 ≈1.0（健康模型必挂）。按 D15（win/rival 由 base 定）改为**竞争色口径**：same_flip=P(swap-same 答案==base 竞争色)。排练数据实证：竞争色口径=0.0（干净对照），自身色口径=1.0（平凡）。此为测量语义澄清，阈值 0.20 不变。
- 排练技术门：archive 逐值相等门在排练无归档参照时 vacuous（archive_gate=False），launch 保持 390/390 严格门。排练 36 行薄数据下多个颜色组 <min_group 被置零 → T1/T2 判决预览无意义，排练仅作接线门（anchor=1.0、repeat 逐位相等、sham KL=0 全过）。
- selftest 4 场景判决不变，重新冻结。

### §10-8 2026-12-06 launch 前置门两处修复（重冻）
- smoke 归档门：acquire 在 smoke/rehearsal 模式原 archived=None → archive_exact=0，launch 的 smoke 门（archive_exact==archive_total，验证 base 复现归档）恒挂。修复：archived 参照在所有模式加载（smoke 行是归档题库子集，base 逐值复现照常检验）。
- 时长投影门：原公式把引擎加载时间摊进包单价（4 包 smoke 含加载 246s → 虚估 4314s）。修复：summary 新增 load_seconds 与 pace_seconds（剔除加载的包单价），投影=pace×(全量包数+3)+加载时间 < CAP×0.5。预算语义不变（CAP=3600，预估全量 ≈1450s）。
- selftest 判决不变，重新冻结。

### §10-9 2026-12-06 时长投影门改中位数口径（重冻）
- smoke 首包含一次性权重流式 I/O，均值包单价（57.2s）高估全量时长；中位数包单价是对稳态前向更准的估计（≈36s，投影 ≈1260s，与 §8 预算 1200s 量级吻合）。投影门改为：中位数包单价×(全量包数+3)+加载时间 < CAP×0.5。属管道口径修正，非阈值放宽（估计更准、门限不动）。selftest 判决不变，重新冻结。

### §10-10 2026-12-06 投影门差分修正（重冻）
- per_packet 的 seconds 为累计墙钟（自启动起），中位数误取累计值。修正：一阶差分还原单包时长后取中位数（≈35.5s，投影 ≈1246s < 1800s）。selftest 判决不变，重新冻结。
