# COLOUR_P5F_GLM9_BANDMAP_PREREG_v1

Phase 3866。3858 任务④ + v5 大任务③：L24 三线重合（P5c dom 峰 / P5a 神经元
跃升 / P3m 承载起点）目前只在颜色任务上成立。本轮在第二任务域（两位数加法）
重复 probe-LES 对，判层带边界是架构性质还是任务性质。

## 冻结协议

- 模型：GLM-9B，bf16，kv_bf_glm9.Engine，no_grad。
- 任务域：prompt = "Question: What is {a} plus {b}? Answer: {c}"，
  a,b ∈ [3,49] 独立采样，c = a+b < 100（两位数单 token，已验证）。
  N=200（smoke 8）；pairs：src = (a+1)+b → cj = c+1（最小差反事实）。
- 评分词元：数字 token id 表 0-99（全部单 token 验证）；ci=token(c)，cj=token(c+1)；
  Δmargin/flip 与 P3m 同构。
- **E1（probe 侧）**：全层 MLP 神经元捕获（last position，P5a 机器），
  因子 = c 的个位（10 类）；eta²(c 个位) top-64 real_top 层剖面；
  **跃升点定义（冻结）**：argmax over b∈[16,32] of (real_top[b+1] − real_top[b])。
- **E2（LES 侧）**：窗扫描 {8,12,16,20,24,28,32,36,38}；子空间 = P3m
  colour_space 同构（类 = c 个位，10 类质心 SVD top-10）；patch = P3m
  run_patch_at 同构（D = V@(Hout_src − H_win[i])，dose 1.0）；
  **承载起点定义（冻结）**：flip 剖面中首个 ≥ 0.5 的窗（沿层递增首次达到）。
- 对照：flip 剖面单调性检查（P3m dose_monotone 语义）。

## 判决门（冻结）

- **BAND-INVARIANT**：跃升点 ∈ {L22..L26} 且承载起点 ∈ {L28..L32}
  → L24 三线重合是架构性质（任务不变）。
- **BAND-SHIFTED**：跃升点与承载起点都存在（剖面有明确跳升、flip 有明确
  临界层）但落在上述区间外 → 层带是任务性质（逐任务测绘）。
- **BAND-ABSENT**：real_top 剖面无 ≥2× 跳升 或 flip 全窗 < 0.5
  → probe-LES 对不跨任务成立（颜色域特异）。
- **BAND-PARTIAL**：其一成立其一缺席 → 如实并列。

## 预算

E1 采集 200 行全层 ≈ 3 分钟；E2 9 窗 × 3 forward 组 × 200 行 ≈ 55 分钟。
