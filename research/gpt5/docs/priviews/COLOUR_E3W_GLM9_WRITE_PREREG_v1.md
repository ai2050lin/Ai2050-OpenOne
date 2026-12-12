# 颜色线 E3-W 预注册：GLM4-9B 写入窗跨模型移植（C2 口径）

## 0 状态
- 预注册版本 v1，冻结前唯一有效文本。判据阈值一经冻结不得改动（修订须追加 §10）。
- 姊妹文档：`COLOUR_C2_WRITE_PATH_PREREG_v1.md`（Qwen3-14B 原轮，判决 MLP-WRITE-DOMINANT + COLOUR-SPECIFIC + WINDOW≤B3，run-opvughf8）；`COLOUR_E3R_GLM9_READOUT_PREREG_v1.md`（读出边移植，S*={L24,L23}）。
- 本轮是 E3 收官三边计划（读出窗 E3-R ✓ / 写入窗 E3-W / 系数层 E3-C）的第二边。

## 1 问题与假设
- (Q1) GLM4-9B 上「按物体索引的颜色」是否也由物名 token 位置的 MLP 写入与注意力写入（残差加法项）承载？累计切断是否使行为崩塌？
- (Q2) 崩塌是否物名特异（对照同宽度随机位置同类切断）？
- (Q3) 写入窗口是否在最早层段完成（与 Qwen C2 的 WINDOW≤B3、相对深度 ≤7.5% 对照）——写入边跨模型迁移吗？
- 主假设（写入边迁移）：两通道累计切断均显著崩塌、效应物名特异、onset 落在最早层段（首点 L=1 即达 50% 全量跌幅，或 onset≤10 / 相对深度 ≤25%）→ WRITE-EDGE-TRANSFERS。
- 备择一：通道显著但窗口在中/晚层 → WRITE-EDGE-DIFFERENT（线索级，不入排除集）。
- 备择二：跌幅与随机位置对照无异 → NOT-COLOUR-SPECIFIC（线索级）。
- 备择三：两通道均无信号 → NO-WRITE-SIGNAL（写入边跨模型不成立，入排除集须附 MDE）。
- 备择四：基线色词率 <0.50 → BASELINE-WEAK（判据降级，M 只作线索）。

## 2 材料
- 复用 E3-R 已落盘的 GLM 重分词材料 `unaided_colour_e3r_glm9_readout_v1/questions.jsonl`（390 道无档案物名问色题，195 物体 × 2 问法；GLM4-9B 裸编码，物名 span 字符锚 + piece 覆盖，冻结时 390/390 roundtrip 验证）。
- 冻结时同时用同一代码重新生成并与 E3-R 落盘文件逐字节比对，一致方可冻结（防双份漂移）。
- 十一色 choices 用 GLM 词表扫描（'Ġ' 前缀 piece，strip 后等于色词的单 token，E3-R 已验证）。
- 随机位置对照种子用 MATERIAL_TAG='unaided-colour-e3w.material.v1' 与 METHOD 解耦（R-MET-51/R-MET-47）。
- 单模型 GLM4-9B 原生 BF16 单快照（models/hf/glm4-9b-chat-hf）。

## 3 布局
- 原生 BF16 CUDA，每批 12 行、宽 28、与 E3-R 相同的分块与行序。
- 前向为整宽并行臂流（C2 v2 结构）：层循环一次、30 臂状态在层内并行推进；每臂在层 b<cut 时把目标位置（物名 span 或随机对照）的通道写入置零：
  - mlp 通道：置零该位置该层的 MLP 中间激活（gate_up 输出，等价移除 down_proj 写入）；
  - att 通道：置零该位置该层的注意力 o_proj 输出。
- GLM4-9B 层内结构（与 Qwen 同构）：input_layernorm → q/k/v 分离投影（带 bias）→ 部分旋转（0.5）→ SDPA（GQA 16 组）→ o_proj → 残差 → post_attention_layernorm → gate_up MLP → down_proj → 残差。
- 跨模型无逐值基线锚：技术门按 E3-R 口径改换（见 §5）。

## 4 臂（30）
- base；mlp-cut@L 与 att-cut@L，L∈{1,4,8,12,16,20,24,27,30,33,36,40}（累计切断，层 0..L-1）；
- rnd1/rnd2-mlp@40 与 rnd1/rnd2-att@40（确定性伪随机同宽位置集对照，避开真 span 与两端格式位）；
- sham@0（无改动走完整干预代码路径）。共 30 臂。
- 机制剖面本轮不采集（B34 单元/头提名是 Qwen 专属；GLM 系数层边留待 E3-C 先做单元提名）。

## 5 技术门（跨模型锚改换，E3-R 口径）
- tokenizer roundtrip 390/390（decode(input_ids)==题面文本）；
- 末批同布局重复前向全词表逐位相等；
- 全部 sham KL ≤0.02；
- **臂族接线自检门（R-MTH-35）**：|logits(mlp-cut@1)−logits(mlp-cut@40)| 与 |logits(att-cut@1)−logits(att-cut@40)| 的全词表最大差均 >0（防「cut 条件失效全臂等值」缺陷复发）；
- 可用性门：基线色词率 ≥0.50。
- 任一技术门不过 → TECH-FAIL，不作科学判定。

## 6 主判据（与 C2 逐条对应）
1. 通道必要性：D_ch=mean_objects[M_base−M(ch-cut@40)]，ch∈{mlp,att}，按物体整群自助 2000 次；过门 = d≥0.20 且下界>0 且双侧 p<0.05（期望符号跌幅>0，R-MET-50）；零方差退化护栏（R-MET-49）。
2. 通道主导：dom=D_mlp−D_att 物体配对自助；下界>0 → MLP-WRITE-DOMINANT，上界<0 → ATT-WRITE-DOMINANT，否则 MIXED-WRITE。
3. 颜色特异性：Δspec_ch=D_ch−mean(D_rnd1-ch@40,D_rnd2-ch@40)，机制假设=物名位置跌幅更大（R-MET-50）；显著通道内 BH 5% + 方向门（d≥0.20 且下界>0）。
4. 窗口：onset_ch=min{L∈点集: mean跌幅_ch(L)≥0.5×mean跌幅_ch(40)}，读法=最后关键写入层 ≤L{onset−1}。
5. MDE（D19/D23）：任何 null 通道入排除集前报告配对 d MDE（n=195，80% 功效）。

## 7 判决
1. 技术门未过 → TECH-FAIL。
2. 基线色词率 <0.50 → BASELINE-WEAK（线索级，M 判据不作硬门）。
3. 两通道均不过 → NO-WRITE-SIGNAL：「GLM4-9B 物名位置 MLP 写入与注意力写入均不承载答前颜色读出」入排除集（带 MDE）。
4. 否则 {MLP-WRITE | ATT-WRITE | MLP-WRITE-DOMINANT | ATT-WRITE-DOMINANT | MIXED-WRITE} × {COLOUR-SPECIFIC | NOT-COLOUR-SPECIFIC} + WINDOW≤L{onset−1}。
5. COLOUR-SPECIFIC 且 onset≤10（相对深度 ≤25%）→ WRITE-EDGE-TRANSFERS（写入边升级 E3，与 Qwen C2 的 WINDOW≤B3 / onset=1 形态级一致）；onset>10 → WRITE-EDGE-DIFFERENT（线索级）。
6. NOT-COLOUR-SPECIFIC → 切断效应属一般计算维持（线索级）。
7. E3 收官判据（预登记于 E3-R）：三边中 ≥2 条形态级迁移即成立。本轮若 TRANSFERS 且 E3-R 已 NOUN-SPECIFIC+LOCALIZED → 写入/读出两边成立，E3-C（系数层）成为收官第三边。
8. 判决后不调阈值（修订须预注册追加 §10）。

## 8 功效与预算
- 195 物体 × 2 帧整群配对自助：d=0.20 时功效 0.993；MDE 随协议报告。
- 预算 GPU 5400 s；30 臂整宽并行臂流 ≈ C2 单臂成本的 0.75×（宽 28 vs 64），预计全程 <1200 s；排练+smoke 先行，projected < CAP×0.5 方可 launch。

## 9 范围
- 只干预物名/随机 token 位置的 MLP 与注意力残差加法项；嵌入与 LayerNorm 直通未干预。
- NO-WRITE-SIGNAL 只否定这两条写入通道在 GLM4-9B 上成立。
- 跨模型比较只到形态级（通道结构/特异性/窗口相对深度），不主张层位逐层对应（GLM4-9B 与 Qwen3-14B 深度/宽度不同）。
- 随机对照覆盖一般内容词扰动（R-MTH-29 随机对象值）；跨运行锚只锚种子不变量（R-MET-47/51）。

## 10 追加修订
（预留）
