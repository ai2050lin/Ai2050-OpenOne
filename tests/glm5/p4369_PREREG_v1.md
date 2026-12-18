# P4369 PREREG v1 — 轴间干涉的类对竞争检验（2026-12-16 22:18 冻结）

## 0. 查重

受信中心查询：P4346 轴间干涉（单轴臂 own 0.477 > 全 3 轴臂 0.218）
的机制分辨（类对锁定 vs 竞争漂移）为本项目首次登记（v3.51 开放
问题 5 延伸：gemma 双轴/干涉与类对结构的关系）。装置复用 P4346
（自身投影放大臂公式逐字同构）+P4340 src_dm 全轴臂；新增逐句
argmax 落盘与 full 臂。GPU 小（每模型 <2min），串行直接运行。

## 1. 问题

P4346 发现 U_src 三轴存在抵消干涉（单轴放大优于三轴同时放大），
机制未分辨：
(a) **类对锁定**——每轴效应限于自身类对端点（argmax 回到
    {kd, ks} 双峰，第三类少）；干涉=多轴把句往各自类对拉扯；
(b) **噪声饱和**——大剂量扰动使 argmax 随机化（第三类升高，
    轴特异性消失）。
P4364/P4367 已定案三轴=类对质心方向谱（qwen 轴0↔动物/家电），
类对锁定是几何预期。

## 2. 材料（冻结复用）

P4338 states（Hr，step1-4）、P4342 base、P4340 raw（ks/kd 与
d0_med 锚 ref）、P4319 source_subspaces（U_src，锚）、P4364
supp pair_axis_full3（轴类对归属登记）。注入公式=P4346 逐字同构
（Hp=Hr+(c·λ·v_j)·U_j，v=λ·(D@U_src.T)，c∈{1,4}）；full 臂=
三轴同时放大（同 c）。

## 3. 设计

每模型（qwen 主判，gemma 登记）、每步 si∈{1..4}：
- 臂：ax{0,1,2}×c{1,4} 单轴（6）+ full3×c{1,4}（2），共 8 臂；
- 读出：逐句 3 类 argmax+logits 落盘；
- 谱统计（valid 句）：own_kd（argmax==kd）、own_ks（==ks）、
  third（==第三类）。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-3RD（类对锁定门）**：单轴臂（c1，三轴池化）third 占比：
  - < 0.15 → **PAIR_LOCKED**（轴效应限于自身类对双峰）
  - ≥ 0.30 → **SATURATION**（第三类显著=噪声化）
  - 其间 → **PARTIAL_LOCKED**
- **G-FULL（干涉机制门）**：full3_c1 臂 vs 最强单轴臂（c1）：
  - full third − best_single third ≥ 0.10 → **COMPETITION_DRIFT**
    （干涉=多轴竞争把句推向第三类）
  - full 与最强单轴逐句 argmax 一致率 ≥ 0.80 → **DOMINANT_SUPPRESS**
    （干涉=次轴被主轴压制，full≈最强轴单独作用）
  - 其余 → **MIXED**
- 判决名：INTERF_{PAIR_LOCKED|PARTIAL|SATUR}_{COMPET|SUPPRESS|MIXED}。
- 登记性：各臂 own_kd/own_ks/third 谱、轴×目标类矩阵（ks→argmax
  迁移矩阵）、full 逐句一致率矩阵、与 P4346 own 率逐位对照锚
  （disagree≤0.02）。

## 5. 失败动作

冻结文件缺失 → 中止；d0_med 锚差 >1% → 中止；P4346 对照锚
disagree>0.02 → 中止（装置漂移）。先落盘 raw 再判决；report 含
逐步×逐臂全表。
