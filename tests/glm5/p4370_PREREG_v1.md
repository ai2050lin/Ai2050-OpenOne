# P4370 PREREG v1 — rand 大剂量塌缩类决定机制（2026-12-16 22:23 冻结）

## 0. 查重

受信中心查询：rand 方向大剂量注入的塌缩类决定机制（投影对齐 vs
步状态）为本项目首次登记（P4363 登记开放项：rand_c8 塌缩目标逐步
漂移 maxfrac 0.55-0.76 非固定单类）。装置复用 P4347 rand 臂构造
（逐字同构，新种子空间），GPU 小（每模型 <2min），串行直接运行。

## 1. 问题

P4363：主轴 ±γ≥4 塌缩类=方向端点类（确定性、跨步稳定），rand_c8
塌缩类逐步漂移且分布混合。两个候选机制：
(a) **投影对齐**——rand 方向 u 与逐句 delta D_i 的标量积符号决定
    推向：u·D_i>0 → 推向 kd（delta 正向），<0 → 推向 ks；
(b) **步状态**——塌缩类由生成步 base 态倾向决定，与 u 无关。

## 2. 材料（冻结复用）

P4338 states（Hr，step1-4）、P4342 base、P4340 raw（ks/kd）、
d0_med 锚（qwen 733.93/gemma 12283.86）。rand 方向：与 P4347 逐字
同构（Q=orthonormal_rows(rng.standard_normal((3,dim)))，u=Q[0]/norm），
种子空间 43700+si*100+k（k=0..7，与 P4347 的 4347+si 无重叠），
剂量 c=8·d0_med（P4363 摧毁 regime 内）。

## 3. 设计

每模型、每步 si∈{1..4}：8 个独立 rand 方向 × c8 注入，逐句 3 类
argmax 落盘。分析：
- **P1 一致率（主门量）**：逐句预测塌缩类
  pred_i = kd if (u·D_i)>0 else ks；一致率 = mean(argmax==pred)，
  valid 句内、全部方向×步池化。
- 登记性：每方向×步的 argmax 直方图与 maxfrac、u 在 U_src 上投影
  系数谱、|u·D_i| 分布、逐步池化塌缩类分布。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-PROJ（主门）**：P1 一致率：
  - ≥ 0.60 → **PROJ_DETERMINED**（塌缩类由 rand 方向与逐句 delta
    的对齐符号决定）
  - < 0.40 → **STATE_DETERMINED**（与方向无关，步状态主导）
  - 其间 → **PARTIAL_PROJ**
- 对照基线：随机猜测基线 = max(mean kd-freq, mean ks-freq) 登记；
  P1 一致率须高于基线 +0.10 才判 PROJ_DETERMINED（防边际偏置）。
- 判决名：RANDDRIFT_{PROJ|PARTIAL|STATE}。

## 5. 失败动作

冻结文件缺失 → 中止；d0_med 锚差 >1% → 中止。逐句 argmax 全落盘；
report 含逐步×逐方向全表。
