# P4329 PREREG v1 — 句尾位置机制层级归因（2026-12-16 16:40 冻结）

## 1. 科学问题

律 2 v3.1（理论 v3.38）：**SRC 写通路存活 ⇔ 类词占据句尾 token 位置**（12 帧 0 反例 qwen）。
本相定位其机制面：**模型在哪个层「感知」类词是否句尾**——写通路几何换位的层级。

## 2. 材料（冻结）

- **SRC**：P4314 源材料逐字复用（`P14.build_pairs(P14.build_entities())`，6 类对×4 量词
  ×4 系词×13 实体 = **1248 行**，rece/don 对照；字符集与新材料不相交由 P4319 保证）。
- **G0**（类词句尾）：P4319 帧 F1 = `{e}算{cls}`，`P19.build_pairs_new()` fi==0，**156 行**。
- **G5**（类词+呢）：P4319 帧 F3 = `{e}算不算{cls}呢？`，fi==2，**156 行**。
- 类词表 `CLS_WORDS = ['水果','动物','家电']`（P19 冻结）；donor/receiver 语义逐字沿用
  P4319（flip = patch 后 argmax == donor 类词 id，valid = base argmax == ks）。

## 3. 采集（GPU，两模型串行 qwen→gemma）

`capture_all(model, sents, nl) -> (nl, n, hid) f32`：全层末列状态，代码路径与
`P19.capture_last` 逐字同构（batch_prep_safe + CHUNK=48 + 同 block 循环）。
采集集：src_r/src_d（1248）、g0_r/g0_d、g5_r/g5_d（各 156）。全部 npz 落盘后才进分析
（先落盘纪律）。

### 位级锚（selftest/smoke）

- **A1**：g0_r/g5_r/g0_d/g5_d 末层行 == `p4324_frame_map/states_{mdl}.npz` 的
  `Hr_G0/Hr_G5/Hd_G0/Hd_G5` 逐位相等（同代码路径确定性复现）。
- **A2**：src 末层 D=src_d−src_r 的 top3 能量占比 == `p4315_principal_angles/report_{mdl}.json`
  `pca_energy_top3_frac`，容差 5e-5（round4 存档）。

## 4. 分析（零 GPU，从 npz）

### A 几何曲线（全部层）

每层 L：D_L = don−rece；U_src@L = top3(D_src_L)、U_g0@L、U_g5@L（156/1248 行 SVD f64）。
主角度曲线：ang(SRC@L, G0@L)、ang(SRC@L, G5@L)、ang(G0@L, G5@L)。

### B LOO 类读出曲线（描述性）

每层每帧：donor 态最近质心余弦读出（kd 分组，留一行出质心），accuracy(L, frame)。

### C 因果臂（GPU，全部层 × 两帧）

对帧 F∈{G0,G5}、层 L∈[0,nl)：层内 patch：h_p = h_r@L + (D_L(row) @ P_srcL.T)，
从 L 续算至末层读 logits；flip(F, L) = (argmax==kd)[valid]。valid 定义在最终层
base（无 patch）上，同 P4319。
- 完整性锚：L=0 与 L=nl−1 处「零 delta 续算」== base 逐位（每模型 2 探针层抽查）。

## 5. 判决门（预注册）

- **L\*_geom**：ang_top1(SRC@L, G5@L) > 30° 连续 ≥3 层的首层。
- **L\*_caus**：flip(G5, patch@L) < 0.30 连续 ≥3 层的首层。
- **PASS = LAYERLOC_CONCORDANT**（逐模型）：|L\*_geom − L\*_caus| ≤ 3 层；
  否则 **LAYERLOC_DIVERGENT**。
- 附带记录（非门）：flip(G0, patch@L) 全层曲线（预期全程高；若早层 <0.30 登记
  G0-EARLYDROP）；两模型 L\* 差异为描述性对比。

## 6. 硬伤与边界（登记）

- patch 臂为层局部几何（U_src@L 层内估计），非跨层单一方向；「换位层级」结论限定
  于该口径。
- G5 仅一种疑问形态（呢 后缀）；SRC 子空间 1248 行估计稳定，G0/G5 156 行（top3
  尚可，top5 不稳——只报 top3）。
- 读出经 lm_head（bf16 cast f32），中间层 logits 为探针口径非模型行为。
- 预算：GPU ≈ 6-10 min/模型，串行，≤3h 直接执行。

## 7. 失败动作

任一锚失败 → 停止分析，登记后修仪器（不重采判决数据）。
判 DIVERGENT → 理论 v3.39 候选：律 2 的机制面改写（几何换位与因果失效解耦）。
- **v1.2 补充（18:15）**：gemma 批组成敏感实测（probe p4329_batch_probe）：
  全副本批 base rel dev 2.24%（48 行整块）/尾部块更大（156 行集实测 20%）；
  group=1（单副本=标准批）偏差 0.0000。故 gemma 臂用 group=1（速度可接受，
  gemma 近全驻留），qwen 维持全副本批（rel<2% 过门）。零-delta 自检
  （copies==base）group=35/12/1 均 0.0000；group=6/3 出现 1536 异常值（登记，
  未采用该分组）。
