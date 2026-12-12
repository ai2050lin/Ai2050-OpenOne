# COLOUR_P5G_GLM9_ARITHFLOOR_PREREG_v1.1

v1.1（smoke 诊断后修订，冻结）：zero-shot 诊断发现 GLM-9B raw completion
通道完全不做加法（3 种格式 × chat/few-shot 对比：zero-shot 0/8 全部格式、
chat wrap 0/4、few-shot 4/4）——P5f 材料无效。修订：全部材料加 **few-shot
前缀**（固定 4 个示范对，个位数加法，与测试行数字不重叠），在 few-shot
材料上重跑地板 + 完整 probe-LES 对（E2 七窗双因子全量，不再 subset）。

Phase 3868。P5f（3866）判决 BAND-ABSENT 的硬伤①③补救：加法域 200 条未测
行为地板，且只测了个位因子。本轮先测行为地板，再按地板结果重跑正确子集
E2（个位 + 十位双因子），判 BAND-ABSENT 是任务型差异还是材料弱。

## 冻结协议

- 模型/材料：GLM-9B；P5f gen_add_materials(200, seed=38661) 同款。
- **Stage 1 行为地板**：base forward 一次，last position 对数字 token 表
  （' 0'..' 99'，全单 token）argmax；记录：准确率（==c）、个位准确率
  （pred%10==c%10）、十位准确率、按 c 十位分层的准确率。
- **Stage 2 正确子集 E2 重跑**（个位 + 十位双因子）：
  - subset = pred==c 的行（pairs 同步裁剪）。
  - 窗 {16,20,24,28,32,36,38}（7 窗）。
  - 子空间：P5f colour_space 同构，classes=个位（10 类）与十位（2-9）各一。
  - patch：P3m run_patch_at 同构，dose 1.0，D=V@(Hout_src−H_win[i])。
  - 评分：flip（lg[cj]>lg[ci] 率）+ med Δmargin。
- 承载起点（承载窗）定义同 P5f：flip 首达 ≥0.5 的窗。

## 判决门（v1.1 冻结）

- **ARITH-FS-CONFIRMED-ABSENT**：floor_fs ≥ 0.8 且 few-shot 材料上
  个位/十位双因子全窗 flip < 0.1 → 任务型差异确认：即使模型会做加法，
  计算型任务也无构型子空间承载（P5f BAND-ABSENT 归因成立）。
- **ARITH-FS-CARRIER-PRESENT**：floor_fs ≥ 0.8 且某因子出现承载窗
  （flip 首达 ≥0.5）→ P5f 判决被推翻：计算型也有构型承载，来源-组织
  对应律获得反例（须修订为「承载=层带必要非充分」类更弱命题）。
- **ARITH-FS-TENS-CARRIER**：个位全窗 <0.1 而十位出现承载窗 → 数值承载
  按量级（十位）组织而非词形（个位）。
- **ARITH-FS-FLOOR-LOW**：floor_fs < 0.8 → 本模型加法不可测，如实记录
  （few-shot 也无效则谱系检验改用其他计算任务）。

## 预算

base 1 + 7 窗 × (capture 1 + 2 臂) ≈ 22 forward 组 × ~170-200 行，GPU ≈ 45 分钟。
