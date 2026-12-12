# COLOUR_P5D_GLM9_KDOSE_PREREG_v1

Phase 3864。P5b（3860）判决 SUBSPACE-DOMINANT，但「完全分布式」结论限定于 K≤256：
top-256 色神经元值替换 flip 0/990。本轮补课 K 剂量曲线，判承载是否在更大 K 下
可由神经元值替换打开。

## 冻结协议

- 模型：GLM-9B（models/hf/glm4-9b-chat-hf），bf16，kv_bf_glm9.Engine，no_grad。
- 材料：P3m 材料（gen_rows：66 originals + 198 反事实 src），与 P5b 相同。
- Roster 选择规则（冻结，与干预材料独立）：P5a nn_capture.npz 的 pooled eta²
  （P3i 264 行 colour 标签）top-K，K∈{512,1024,2048}，每窗独立选择。
  K=2048 占 13696 的 15%。
- 窗：{L30, L38}（承载起点 + 满翻转锚）。smoke 只跑 L38，item 子集 3 个。
- 干预：块 b MLP 中间态 last position 值替换 patch（P5b run_neuro_patch 机器）。
- 臂（每窗）：
  1. neuro@512 / neuro@1024 / neuro@2048（roster top-K）
  2. rand@2048（随机 2048 坐标，同源值）——大 K 平凡扰动对照
  3. mism@2048（roster top-2048，错配源 perm_global）——内容特异性对照
  4. subspace 锚（P3m 10 维子空间 patch@1.0）——复现一致性
- 评分：P3m 同构（色词元 logits Δmargin 中位数 med、flip 率；198 对）。
- 零分布：rand@2048 的 med sd。

## 判决门（冻结）

以 flip@2048（neuro）与 flip@rand2048 为主判，med 单调性（dose_monotone）辅助：

- **DOSE-FLAT**：flip_neuro@2048 < 0.1 且 flip_rand@2048 < 0.1
  → 承载不可由神经元值空间在大 K 下打开；「构型子空间=有效张成」定量强化。
- **DOSE-ASCENDENT-DISTRIBUTED**：flip_neuro@2048 ≥ 0.3 且 flip_rand@2048 < 0.1
  且 med[512→2048] 单调 → 完全分布式确认：值空间可达但与选择性无关。
- **DOSE-THRESHOLD**：flip_neuro@2048 ≥ 0.3 且 flip_neuro@1024 < 0.1
  且 flip_rand@2048 < 0.1 → 阈值式切换。
- **DOSE-CONFOUND**：flip_rand@2048 ≥ 0.3 → 大 K 平凡扰动，neuro 结果不可解释。
- **DOSE-MARGINAL**：0.1 ≤ flip_neuro@2048 < 0.3 → 中间地带，如实并列。

辅助判读：mism@2048 flip 应显著低于 neuro（内容特异性）。

## 预算

2 窗 × 6 臂 × 198 对 forward ≈ GPU 35 分钟。
