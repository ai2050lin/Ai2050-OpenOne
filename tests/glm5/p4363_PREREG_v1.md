# P4363 PREREG v1 — 摧毁 regime 类分布直接验证（2026-12-16 21:58 冻结）

## 0. 查重

受信中心查询：摧毁态（γ≥2 大剂量）argmax 类间结构与跨臂吸引子一致性
的直接验证为本项目首次登记（HANDOFF 队列第 25 项第 1 条）。装置/材料/
锚全部复用 P4347 冻结件，仅改读出落盘粒度（逐句 3 类 logits 而非聚合
own_rate）。GPU 小（<3 min/模型），串行直接运行。

## 1. 问题

P4347 判决「γ≥2 全局剂量下所有扰动臂塌缩机会水平 1/3」（own_rate
0.321-0.341≈1/3）。该聚合值与两个截然不同的摧毁机制兼容，未分辨：

(a) **均匀随机摧毁**——argmax 在 3 类均匀分布（各 1/3），不同扰动臂
    各自独立随机 → 信息完全随机化；
(b) **退化吸引子摧毁**——摧毁态由句子内容确定性决定（边际可能均匀但
    逐句跨臂一致）或全局塌缩到单类（边际结构化）。

这决定律 2 v3.10 摧毁 regime 的理论表述（随机化 vs 退化态）与后续
机制研究（吸引子定位是否可行）。

## 2. 材料（冻结复用）

- P4338 states（Hr，step1-4）、P4342 base npz（3 类 logits+valid）；
- P4340 raw（ks/kd 行结构）、P4346 report（主轴冻结规则）；
- P4347 冻结常量：主轴 qwen=轴 0 / gemma=轴 1；d0_med 锚
  （qwen 733.93 / gemma 12283.86，容差 1%）。

## 3. 设计

每模型（qwen 主判，gemma 登记）、每步 si∈{1..4}：

- **A0 锚臂**：Hr 无扰动 → cls_logits_batch → 与冻结 P4342 base
  逐位对比（max|dev| ≤ 1e-4，失败中止）。
- **干预臂**：ax{j*}{±}×γ∈{2,4,8}（6 臂）+ rand_c8（1 臂），共 7 臂；
  构造公式与 rand 种子（4347+si）与 P4347 逐字相同。
- **读出**：逐句 3 类 logits（f32）+ argmax 全落盘。

摧毁态定义（冻结）：γ≥4 的 4 臂（+g4/+g8/−g4/−g8）+ rand_c8；
γ=2 为过渡区登记性。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-UNIFORM（主门）**：摧毁态全部臂×步 valid 句 argmax 联合直方图：
  - χ²(2) p ≥ 0.01 或 (p<0.01 且 max_class_frac − 1/3 < 0.05)
    → **UNIFORM_DESTRUCTION**
  - p < 0.01 且 max_class_frac − 1/3 ≥ 0.05 → **STRUCTURED_DESTRUCTION**
    （登记偏离方向：ks 富集 or 单一吸引子类）
  （双判据防高功效假阳性；跨臂×步重复观测的相关性使 χ² p 偏紧，
  效应量为裁决项。）
- **G-CONS（吸引子门）**：三臂组（+g8/−g8/rand_c8）逐句 argmax 三臂
  全同意率 obs vs 独立预测 E=Σ_c p̂_c³（p̂=三臂池化边际）：
  - obs ≥ E+0.20 → **SINGLE_ATTRACTOR**
  - |obs−E| < 0.05 → **INDEPENDENT_RANDOM**
  - 其间 → **PARTIAL_SHARED**
- 判决名：DESTR_{UNIFORM|STRUCTURED}_{SINGLE|INDEP|PARTIAL}。
- 登记性：γ2 过渡区直方图、翻转目标分布（argmax≠ks 句的类别分布）、
  逐步×逐臂全表（P4340 缺口教训）、A0 锚 dev。

## 5. 失败动作

冻结文件缺失 → 中止；d0_med 锚差 >1% → 中止；A0 锚 dev >1e-4 → 中止。
逐句 logits 先落盘 raw，再跑判决（先落盘纪律）。
