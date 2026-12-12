# COLOUR_P5M_GLM9_INTERFERE_PREREG_v1

Phase 3874. Freeze: 2026-12-09. E2, GPU (GLM-9B, cuda, serial).

## 一、动机

P5h（3869）两对象检索 floor=1.0 但七窗 max flip 0.095（承载失败）；P5j（3871）联合 (noun,colour) 子空间也不承载；P5k（3872）排除询问位置混淆。剩余两个候选解释：(a) 干扰物的**竞争性属性**（颜色维度上的第二个不同颜色）破坏承载；(b) 两对象绑定结构本身。本实验用最小对分离二者。

## 二、材料（同长度最小对，同一 rng 流配对）

统一 rng 流（与 P5H.gen_twoobj seed=38681 完全一致）：每行抽 n1,n2（NOUNS 无放回 2）、c1,c2,c3（COLORS 无放回 3）、s1,s2（SIZES 2）、t1,t2（TEXTURES 2）。

- **臂 A（COMPETITION，P5h 精确复刻）**：`The {n1} is a {c1} {s1} {t1} object. The {n2} is a {c2} {s2} {t2} object. Question: What color is the {n2}? Answer:` 答案 c2，干扰颜色 c1≠c2。逐位等于 P5h 材料（同 seed 同流）。
- **臂 B（REPEATED）**：同骨架，n2 颜色改用 c1（答案颜色在上下文出现两次）：`... The {n2} is a {c1} {s2} {t2} object. Question: What color is the {n2}? Answer:` 颜色维度无竞争（size/texture 仍不同，绑定结构保留）。反事实 src：替换 n2 短语 `is a {c1} {s2}` → `is a {c3} {s2}`（s2 唯一定位，替换第二次出现）。
- **臂 C（ATTRLESS）**：干扰物失去全部属性词：`The {n1} {filler}. The {n2} is a {c2} {s1} {t1} object. Question: What color is the {n2}? Answer:`（filler 无颜色/尺寸/材质词，逐行从池中选 token 数使整句与臂 A 等长；n2 颜色用 c2 保持与 A 一致）。src：替换 `is a {c2} {s1}` → `is a {c3} {s1}`。

三臂共用同一 noun/属性抽样 → 完美配对。自检断言：A 臂逐位等于 P5H.gen_twoobj(200, seed=38681)；B 臂答案颜色在上下文出现恰 2 次；C 臂每行 token 数与 A 臂相等（真 tokenizer）。

## 三、方法（P5h 机器逐位复用）

每臂：floor（11 色 one-step argmax，门 0.8）→ P5H.full_scan（probe-LES：Hw 末位捕获，colour_space 类质心 SVD，src 差投影 D，dose 1.0 patch）→ flip/med/cap 剖面。WINDOWS=(16,20,24,28,32,36,38)。N=200。SMOKE：n=16，windows=(24,38)。

## 四、判决门（冻结）

- FLOOR_GATE=0.8（任一臂 <0.8 → MATERIAL-WEAK）。
- ONSET=0.5，WEAK=0.1（与 P5h/j/k 同门）。
- maxA≥0.1 → **REPLICATION-DRIFT**（P5h 失败未复现，先查复现性，不进理论账本）。
- maxB≥0.5 且 maxC≥0.1 → **COMPETITION-KEY**（颜色竞争是关键变量）。
- maxB≥0.1 且 maxC≥0.1 → **COMPETITION-PARTIAL**。
- maxC≥0.1 且 maxB<0.1 → **BINDING-KEY**（两对象结构本身是关键变量）。
- maxB≥0.5 且 maxC<0.1 → **ANOMALY-B-ONLY**（异常：需重复颜色 token 存在，如实报告不过度解读）。
- 其余 → **CARRY-ABSENT-GENERAL**（失败泛化，质心差族在此模板族失效）。

判决门与阈值写入代码常量；freeze 后不得改动。
