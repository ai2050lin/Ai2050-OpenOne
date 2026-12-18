# P4322 PREREG v1 — F3 换位子空间定位（2026-12-16 15:34 冻结）

## 1. 研究问题与命题

P4319 发现：陈述系词族（F1 算 / F2 归入）跨材料强迁移，疑问帧 F3（`{e}算不算{cls}呢？`）
上源子空间失效（pca3_src 0.013/0.117），但 F3 的 full 翻转高（0.974/0.987）、
base_own_rate 高（0.97+）、delta 仍低维集中（top3 能量 0.60-0.68）→ 假设 **F3 类条件
由另一个低维子空间承载（换位），而非维度弥散或信息丢失**。

P4322 命题（可证伪）：
- **P-A**：F3 自身 delta 场的 top-3 PCA 子空间（U_F3）在 F3 上因果充分（注入翻转
  达标），且与源子空间（PCA3_SRC）及陈述帧子空间分离（主角度大 / 投影能量低）。
- **P-B**：陈述帧族共享性在新材料内部成立（U_F1 注入 F2 行翻转达标）。
- **P-C**：F3 承载维度 = 3（top-5 相对 top-3 无增益）；否则登记为维度开放。

## 2. 数据与对象（全部冻结文件，无重采）

- states：`tests/glm5/result/p4319_m2_xmaterial/states_{qwen,gemma}.npz`
  （H_r/H_d，468×W，f32；行序 = P4319 build_pairs_new：帧 fi 0/1/2 ×
  ks(3) × kd(3≠ks) × 26 实体，每帧 156 行，f32→f64 复算）。
- raw：同目录 `raw_{model}.npz`（mg_base/full/pca3_src/conf3_src/pca3_ins/rand3，
  468×3 margin；pca3_ins=P4319 全池化 top3，保留作对照）。
- 源子空间：`source_subspaces()` 同 P4319（p4314 states SVD top3 + p4305/p4306
  vectors mains_k[last,1:4] Gram-Schmidt；qwen last=39 / gemma last=33）。
- 本相新提子空间（由 states 行切片定义，非新采集）：
  - U_F1 = SVD(D[0:156]) top3；U_F2 = SVD(D[156:312]) top3；
    U_F3 = SVD(D[312:468]) top3；U_P5F3 = SVD(D[312:468]) top5。
  - 全部 orthonormal 行向量、f64、无正负号约定依赖（角度/能量均符号不变）。

## 3. 测量与臂

零 GPU 几何（写 report）：
- 主角度矩阵：{SRC,F1,F2,F3} 两两 3 角度谱 + <30° 共享轴计数。
- 投影能量矩阵 E[fi→fj] = ||D_fi @ U_fj^T||² / ||D_fi||²（fi,j ∈ {SRC,F1,F2,F3}）。
- 每帧能量曲线 top1..top10 + 参与率 PR。
- LOO 最近质心分类（零 GPU，仅几何）：每帧内用自身 top3 投影对 kd 做 6 类
  LOO 最近质心准确率（valid 行），对照全维投影。

GPU 注入臂（patch = H_r + (H_d−H_r)@P^T，P=U^T U，同 P4319 口径；每臂全 468 行）：
- `f1` / `f2` / `f3`：U_F1/U_F2/U_F3 注入。
- `f3p5`：U_P5F3 注入（维度检验）。
- base 臂重算并与 raw npz mg_base 逐位对锚（allclose atol=1e-4，锚失败中止）。
- rand 对照：raw npz mg_rand3（不重跑）。

## 4. 门与判决（v = valid 行 = base argmax==ks）

- G_F3SUFF：flip(f3 | F3 行, v) ≥ 0.50
- G_SPEC：flip(f3 | F3, v) − flip(f3 | F1∪F2 行, v) ≥ 0.15
- G_STMTSHARE：flip(f1 | F2 行, v) ≥ 0.50
- G_RAND：flip(rand3 池化, v) ≤ 0.10
- G_DIM：flip(f3p5 | F3, v) − flip(f3 | F3, v) ≤ 0.05

判决命名 `F3SUBSPACE_{CONFIRMED|PARTIAL|REJECTED}_{STMTSHARE|STMTSPLIT}_{DIM3|DIMOPEN}`：
- CONFIRMED = G_F3SUFF & G_SPEC & G_RAND；PARTIAL = G_F3SUFF & G_RAND；否则 REJECTED。
- 后缀 1 = G_STMTSHARE；后缀 2 = G_DIM。
- 双模型分别判决，池化图景写入 MEMO；任一模型 LOWPOWER（valid<200）加 `_LOWPOWER`。

## 5. 风险与预检

- 行序错位 → selftest 断言逐帧行数/句构造复算一致 + raw mg_base 重算逐位锚兜底。
- F3 delta 幅值可能小于陈述帧 → 注入为相对幅值（patch 用自身 delta 投影），无范数假设。
- sign 歧义：仅使用 U^T U 投影与角度/能量（符号不变量），无定向注入。
- states 复用不重新前向；base 重算仅作锚。GPU 量 ≈ 5 臂×468×2 模型 forward-readout，
  每模型约 3-5 分钟，串行（qwen 先）。
