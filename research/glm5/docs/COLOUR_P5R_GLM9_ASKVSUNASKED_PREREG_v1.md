# COLOUR_P5R_GLM9_ASKVSUNASKED_PREREG_v1

Phase 3878。P5o（3876）判决 CONTENT-AVOIDANCE 的硬伤补救：早期 asked 词位被抑制，但无法区分「ask 条件化抑制」（只压被问属性 → v6 答案通道抑制成立）与「属性词类效应」（所有属性值词都压）。

## 一、材料与机器

- 复用 P5o/P5l 全套：gen_material_v2 全 198 行 single-ask（P5C.SINGLE_ASKS），forward_attn_capture blocks=(2,4,6,8,10,12,14,16,20,24)。
- 留词位距离核（P5o 同款）：k(d) = 非 span token（排除 ground_color/size/texture + attr_name + noun 全部）质量均值，±2 窗移动平均。核与 P5o 逐位同构。
- **每 span 类独立 ratio**：obs = 该 span token 实际质量（头均，按行），pred = k(d) 在该 span 距离处均值；ratio_asked = 行中位数（asked = 与 r['ask'] 匹配的 ground_* span）；ratio_unasked = 其余两个属性值 span 的全部 (row, type) 实例池化中位数。

## 二、判决门（冻结，按序）

1. 锚：L24 asked 质量 vs P5l report ref（0.0841），偏差 >20% → **ANCHOR-FAIL**（不进账本）。
2. 早期 8 窗（L2-L16）计数：
   - asked_low = ratio_asked < 0.7；unasked_low = ratio_unasked < 0.7；unasked_norm = ratio_unasked ≥ 0.7。
   - ≥6 窗 asked_low ∧ unasked_norm → **ASK-CONDITIONED-SUPPRESSION**（v6「答案通道抑制」坐实：抑制按 ask 条件化，非词类效应）。
   - ≥6 窗 asked_low ∧ unasked_low → **WORD-CLASS-SUPPRESSION**（属性词类整体被抑制，v6 须改写为词类抑制层）。
   - 其余 → **SUPPRESSION-MIXED**（如实并列两成分）。
3. 描述量（不设门）：L20/L24 的 ratio_asked vs ratio_unasked——若 asked 吸引（>1.5）而 unasked 不吸引，记 LATE-SELECTIVE-ATTRACTION 描述。

## 三、局限（预先声明）

①unasked span 的值词若与 asked 值词同词表位置相近（如颜色间），抑制可能外溢；ratio_unasked 取池化中位数抗单类噪声，但不分解三类；②单模型单材料族（GLM-9B 颜色域 v2）；③核仍为聚合量，不定位头。

## 四、失败动作

ANCHOR-FAIL → 查捕获机器与材料一致性后再跑；ASK-CONDITIONED 与 WORD-CLASS 均按真实结果落账本并修订 v6 相应段落。
