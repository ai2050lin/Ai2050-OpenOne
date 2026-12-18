# P4364 PREREG v1 — 主轴跨帧/跨实体稳定性（2026-12-16 22:08 冻结）

## 0. 查重

受信中心查询：U_src 主轴（PCA of D_src）跨帧/跨实体稳定性的直接检验
为本项目首次登记（HANDOFF 队列第 25 条第 2 项）。P4363 刚确证主轴
±大剂量塌缩到固定类吸引子（跨步 100% 稳定），主轴对象本身的稳定性
成为下一自然问题。全部用冻结 npz 离线 PCA 完成，零 GPU。

## 1. 问题

P4346-P4363 链全部以 U_src=PCA3_SRC（P4314 冻结材料 D=H_d−H_r 的
top-3 SVD）为注入轴。主轴作为「类对连接轴」候选对象的两个稳定性
问题未检验：

(a) **跨帧**：生成态各步（P4338 step0-4 各自 D=Hd−Hr）的 PCA 轴
    是否与冻结读出态轴（P4314）一致——类轴是否跨帧迁移；
(b) **跨实体**：材料实体构成（26 实体 LOO、split-half）是否改变
    主轴——类轴是否实体样本伪影。

另登记性闭合 P4363 吸引子解释：冻结 PCA1 与 6 类对质心差向量的
对齐（预测：PCA1≈主导类对轴，吸引子类=PCA1 端点类）。

## 2. 材料（冻结复用）

- P4314 states_{qwen,gemma}.npz：H_r/H_d (1248, 5120/2560)——冻结
  U_src 来源（P4319 source_subspaces 同口径重算，须与冻结值一致）；
- P4338 states_{model}_step{0..4}.npz：Hr/Hd (156, dim)；
- 行结构：6 (ks,kd) 类对 × 26 实体，P4340 raw 的 ks/kd 提供索引。

## 3. 设计（零 GPU，纯离线）

1. **锚**：重算 P4314 D_src PCA3，与 P4319 冻结 U_src 逐轴 |cos|≥
   1−1e-6（同数据同算法应精确一致）。
2. **跨帧**：每生成步 si∈{0..4}：D_si=Hd−Hr → SVD top-3；主检验=
   各步 PCA1/2/3 与冻结 U_src 三轴的 3×3 |cos| 矩阵（主角度口径：
   相邻跨积奇异值）；能量谱（奇异值占比）登记。
3. **跨实体**：step0 的 D 行按 26 实体 LOO 重算 PCA1，与全量 PCA1
   |cos| 分布；split-half（13+13，seed 4364）两半轴互 cos。
4. **类对轴对齐**：D_si 按类对分组质心差向量 ĉ_{kd}−ĉ_{ks}（6 个）
   与冻结 PCA1 的 |cos|；argmax 类对 vs P4363 吸引子端点类（qwen
   家电↔动物、gemma 动物↔水果）一致性登记。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-ANCHOR**：冻结 U_src 重算 |cos| ≥ 1−1e-6 全轴，否则中止。
- **G-FRAME（主门）**：各生成步 PCA1 与冻结轴0 |cos| ≥ 0.90 全过
  → **FRAME_STABLE**；任一步 <0.90 → **FRAME_DIVERGENT**（登记
  分化步与轴迁移方向）。
- **G-ENT**：LOO 26 折 PCA1 |cos| min ≥ 0.95 → **ENT_ROBUST**；
  min < 0.95 → **ENT_FRAGILE**（登记离群折与实体）。
- 判决名：AXIS_{FRAME_STABLE|FRAME_DIVERGENT}_{ENT_ROBUST|ENT_FRAGILE}。
- 登记性：3×3 跨帧对齐矩阵、能量谱、类对轴 argmax vs 吸引子类、
  split-half 互 cos、逐步全表（report 含全部数值）。

## 5. 失败动作

冻结文件缺失或形状不符 → 中止；G-ANCHOR 失败 → 中止（口径漂移）。
零 GPU 相位 smoke≈main 属预期；report 先落盘 raw 再判决。
