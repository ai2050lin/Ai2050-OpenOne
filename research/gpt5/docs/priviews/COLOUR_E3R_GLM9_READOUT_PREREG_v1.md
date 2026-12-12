# 颜色线 E3-R 预注册：GLM4-9B 读出窗跨模型移植（C1 口径）

版本 v1 · 2026-12-05 · 阶段编号 Phase 3775（预取）
执行脚本 `tests/gpt5/unaided_colour_e3r_glm9_readout.py`（自 C1 派生）

## 0 背景与目标

颜色机制在 Qwen3-14B 上已收口为四段链（C3/C4 写入端、C1 读出窗 S*={B28,B29,B32}、B5/B34 系数层）。E3（最高证据级）要求跨模型迁移。本轮移植第一条边：**读出窗**——「按物体索引的颜色」由晚层注意力对物名 span 的单次读取承载。模型换 GLM4-9B（glm-4-9b-chat-hf，原生 BF16，40 层 / 4096 宽 / 32 头 / GQA 16 组 / 部分旋转 0.5）。

## 1 问题

Q1 答前位置的颜色读出是否依赖物名 span 注意力输入（累计切断崩塌）？
Q2 崩塌是否物名特异（同宽随机跨度对照）？
Q3 恢复哪几层召回绝大部分跌幅（S* 定位）；S* 是否落在晚层（≥24 层，链长 0.6 以上），与 Qwen S* 的相对位置是否一致？

## 2 材料

同一批已开放 OLD 390 题（195 物体 × 2 问法，CoDa，逐字节沿用题面文本与分块行序）。**分词按模型重做**：GLM tokenizer 裸编码（无 chat 模板），物名 span 用字符锚（frame-0 'Object: '，frame-1 'named here: '）+ piece 覆盖重建，冻结时 390/390 验证（piece 级重构 == 题面文本，span 覆盖 == 物名）。十一色 choices 用 GLM 词表扫描（strip 后等于色词的单 token，含大小写与带空格变体）。

## 3 布局与臂

与 C1 完全同构：原生 BF16 CUDA，批 12 行、宽 28（GLM 分词更紧凑）、LAYERS=40、答前位置分支前向（基线 K/V 缓存 + 分支末位状态）。臂 98：cut@L（L=1..40 累计切断物名 span 对答前位置的注意力输入）、res@l（全切断唯层 l 恢复）、rnd1/rnd2@L（8 点 × 2 通道随机同宽跨度对照，种子用 MATERIAL_TAG 与 METHOD 解耦）、sham@0。

## 4 终点与门

行为终点（硬判据）：全词表 KL(基线‖臂)；十一色组分 M（基线定胜出/竞争色，D15）；实际首 token 及类别；胜出色改变。机制剖面：本轮不采集（B34 单元/头提名是 Qwen 专属，跨模型不迁移；机制剖面留待 E3-C 系数层轮次按 GLM 自身提名重做）。

技术门（跨模型基线锚不可用，改换）：
1. tokenizer roundtrip 390/390（decode(input_ids) == 题面文本）；
2. 末包重复前向全词表逐位相等；
3. 全部 sham KL ≤0.02；
4. 基线色词率 ≥0.50（可用性门）：低于则判 BASELINE-WEAK，M 判据降级为线索，不入排除集。

## 5 主判据（与 C1 同构）

- D_M = mean_objects[M_base − M(cut@40)]，整群自助 2000；过门 = 95% 下界 >0。
- Δ_spec = D_M(noun) − mean(D_M(rnd1@40), D_M(rnd2@40))，机制假设 = 物名跌幅更大（R-MET-50）；过门 = d≥0.20、下界>0、双侧 p、退化护栏 R-MET-49。
- 恢复召回 r_l、S* 贪心 ≥0.80；LOCALIZED |S*|≤5 / MULTI-REGION / DISTRIBUTED-REDUNDANT。

## 6 判决

1. 技术门未过 → TECH-FAIL。2. 基线色词率 <0.50 → BASELINE-WEAK（线索级）。3. D_M 不显著 → NO-RETRIEVAL-SIGNAL（读出边跨模型不成立，入排除集）。4. Δ_spec 不过 → NOT-NOUN-SPECIFIC（线索级）。5. NOUN-SPECIFIC × {LOCALIZED, MULTI-REGION, DISTRIBUTED-REDUNDANT}；**LOCALIZED + NOUN-SPECIFIC + S* 为晚层（min(S*)≥24）→ READOUT-EDGE-TRANSFERS（读出边升级 E3）**；S* 在早/中层 → READOUT-EDGE-DIFFERENT（跨模型结构差异，线索级，不入排除集）。判决后不调阈值。

## 7 功效

195 物体整群配对自助：d=0.20 功效 0.875（与 C1 同）；MDE 随协议报告（D23）。

## 8 范围

单模型单快照（GLM4-9B bf16）、已开放材料、只干预答前位置注意力可见性。LOCALIZED 判决只支持「GLM4-9B 上读出窗局部化」，不直接等同 Qwen 层位逐层对应（两模型深度/宽度不同，只比较相对位置）。机制剖面与系数层（B34 边）不在本轮。

## 9 排除集与账本缺口

本轮预期 E 集 +1（若 NO-RETRIEVAL-SIGNAL）或 +0（迁移成立时记 transfer 成立）。子空间（GLM4-9B 读出窗 C1 口径）不再同口径重开。

## 10 追加修订

（预留）
