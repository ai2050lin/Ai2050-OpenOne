# P4319 PREREG v1 — M2 主检验：跨材料低维子空间泛化（2026-12-16 14:26 冻结）

## 1. 命题（可证伪）

理论 v3.35 低维集中律：类归属行为由跨类对共享 ≈2-3 维主子空间承载。
P4315 LOO 已证同类材料内跨类对泛化。本相检验更强命题：

**H1（主）**：从 P4314 冻结材料（4 量词×4 系词×13 首实体×{X{cp}{cls}} 帧族）
导出的 3 维主子空间（PCA3_SRC=delta top-3 右奇异行；CONF3_SRC=k 槽主效应轴
GS 正交化），在**新材料**（3 个新句式帧 × 26 个新实体 [各类 lst[1:3]]）上仍
满翻转类归属读出。

**H0**：新材料上 frozen 子空间翻转塌向随机基水平（子空间=材料伪影）。

## 2. 材料（冻结）

- 源（零重采，全部来自冻结文件）：
  - PCA3_SRC：`p4314_m2_subspace_race/states_{m}.npz` 的 D=H_d−H_r 的 SVD
    Vt[:3]（f64，与 P4314 main 同口径逐字）。
  - CONF3_SRC：`p4305_qelem_factorial`/`p4306_gelem_factorial` vectors.npz
    mains_k[last,1:4] 经 orthonormal_rows（与 P4314 同口径）。
- 新材料（本相新采，f32 落盘）：
  - 帧（模板词面与源量词/系词词表 {一个,两只,三把,一副}×{是,属于,叫做,作为}
    字符不相交；类词槽除外）：
    F1=`{e}算{cls}`、F2=`人们将{e}归入{cls}`、F3=`{e}算不算{cls}呢？`
  - 实体：P45.HIER 13 类各 lst[1:3]（26 个，与源 13 首实体不相交）。
  - 类词：水果/动物/家电（读出 token 与 P4314 相同，CLS_TOKEN1 逐字复用）。
  - 对：3 帧 × 6 有向类对 × 26 实体 = 468 对（rece=ks 句、don=kd 句）。

## 3. 臂（末层末列态，patch=H_r+(H_d−H_r)@P.T，P=U.T@U）

| 臂 | U | 角色 |
|---|---|---|
| pca3_src | PCA3_SRC（跨材料冻结） | **主臂** |
| conf3_src | CONF3_SRC（跨材料冻结） | 次臂 |
| pca3_ins | 新材料 delta top-3（同材料内拟合） | 上界参照 |
| rand3 | seed 4319 随机 3 正交轴 | 惰性基 |
| full | 全维换态 | 物理上界 |

读出：cls_logits_batch（f32→cast lm_head dtype，与 P4314 逐字同）。

## 4. 门（有效行=base argmax==ks；配对判决按行聚合）

- **G-XM（主）**：flip_pca3_src ≥ 0.50（池化全有效行）。
- G-CONF：flip_conf3_src ≥ 0.50。
- G-RAND：flip_rand3 ≤ 0.10。
- G-RATIO（强 PASS 附加）：r = flip_pca3_src / max(flip_pca3_ins, 1e-9) ≥ 0.70。
- 判决标签（每模型）：
  - **XM_PASS**：G-XM ∧ G-RAND ∧ G-RATIO
  - **XM_PARTIAL**：G-XM ∧ G-RAND ∧ ¬G-RATIO
  - **XM_FAIL**：¬G-XM
  - 仪器保护：若任一帧 base_own_rate < 0.10 致池化有效行 < 200，标签加
    `_LOWPOWER` 后缀（不改门值）；逐帧/逐类对 breakdown 全部落 report。
- 几何佐证（记录不设门）：principal_angles(PCA3_SRC, PCA3_ins) 谱 +
  新材料 delta top-3 能量占比。

## 5. 执行顺序

取号（4319）→ PREREG 冻结（本文件 sha256）→ selftest（6 项，含 patch 恒等
 trap）→ freeze → smoke（2 帧×1 对×2 实体全管线）→ main（qwen 先、gemma 后，
GPU 串行）→ 判决 → MEMO append → HANDOFF。

## 6. 预算与风险

- GPU：每模型 936 句采集 + 5 臂 logits，估 <25 min/模型，两模型 <1h（≤3h 直跑）。
- 风险登记：①新帧尾 token 异于类词位，base_own_rate 可能分化（逐帧 breakdown
  兜底）；②「呢？」类语尾词可能吸收类信息（属材料属性，记入 breakdown 不调门）；
  ③ 26 新实体分词长度不齐→batch 按 P45.batch_prep 宽度处理（P4314 同款）。
