# P4324 PREREG v1 — 帧族→子空间映射方向扫描（2026-12-16 15:44 冻结）

## 1. 研究问题

P4319/P4322/P4323 确证：陈述系词族与疑问帧（算不算…呢？）的类写入子空间分离
（单向失效+3 维超集）。**什么语言特征触发分离？** 将 F1→F3 的差异分解为
可分离因子，逐帧建子空间并做交叉注入，定位决定「F3 簇归属」的最小特征。

## 2. 帧网格（7 帧；26 新实体 × 6 directed 类对 = 156 行/帧）

| 帧 | 文本 | 疑问标记 | 呢 | ？ | 类词末 | 否定 |
| --- | --- | --- | --- | --- | --- | --- |
| G0 | `{e}算{cls}` | 0 | 0 | 0 | 1 | 0 |
| G1 | `{e}算{cls}呢？` | 0 | 1 | 1 | 0 | 0 |
| G2 | `{e}算{cls}？` | 0 | 0 | 1 | 1 | 0 |
| G3 | `{e}算{cls}呢` | 0 | 1 | 0 | 0 | 0 |
| G4 | `{e}算不算{cls}` | 1 | 0 | 0 | 1 | 0 |
| G5 | `{e}算不算{cls}呢？` | 1 | 1 | 1 | 0 | 0 |
| G6 | `{e}不算{cls}？` | 0 | 0 | 1 | 1 | 1 |

- G0/G5 与 P4319 F1/F3 文本逐字相同 → states 直接复用 P4319 states npz 行切片
  （fi=0 → 0:156；fi=2 → 312:468），selftest 断言逐字匹配。
- G1-G4/G6 新采集（5 帧×156×2 forward/模型）。
- 实体与 directed 对与 P4319 完全同源（new_entities + ks≠kd 6 组合）。

## 3. 每帧测量

- U_G = PCA3(D_G)（f64，orthonormal）；U_SRC/U_F3/U_F1 冻结自 P4319/P4322
  （P4319 states 全池 PCA3_SRC=source_subspaces；U_F3=P4322 raw U_F3）。
- 交叉注入（patch=H_r+(H_d−H_r)P^T，仅 logits 域）：
  flip(U_F3→G)、flip(U_SRC→G)、flip(U_G→G)、flip(U_G→F3 行)、flip(U_G→F1 行)、
  flip(rand3→G)（seed 4324）。
- 零 GPU 几何：angle(U_G,U_F3)/angle(U_G,U_SRC) 谱、top3 能量、LOO 类读出。

## 4. 簇归属与判决规则（预注册）

簇归属（每帧，valid 行）：
- **F3-like**：flip(U_F3→G) ≥ 0.50 且 flip(U_SRC→G) ≤ 0.20
- **stmt-like**：flip(U_SRC→G) ≥ 0.50 且 flip(U_F3→G) ≤ 0.20
- **mixed**：其余。

判决 `MAPPING_EXPLAINED`：存在特征 X（疑问标记/呢/？/类词末/否定）使 7 帧
归属被 X 完全决定（X=1 全 F3-like，X=0 全 stmt-like）；报告该特征与二阶
交互。存在帧无法归簇或无特征完全决定 → `MAPPING_PARTIAL`；归属与任何特征
组合矛盾 → `MAPPING_MIXED`。双模型一致为准；单模型分裂登记。

## 5. 风险与预检

- G0/G5 复用行切片必须逐字断言（文本由同一 builder 生成比对）。
- base=rece logits；valid=argmax==ks；n_valid 每帧登记（<100 的帧标 LOWPOWER 帧级）。
- U_F3 冻结自 P4322 raw（f32 存/f64 用）；selftest 复核 U_F3 与 P4319 states
  F3 切片 PCA3 主角度 <1e-6（子空间等价）。
- GPU 预算：采集 1560 forward/模型（约 10-15 分钟）+ 注入 logits（分钟级）；
  双模型串行（qwen 先），总量 <3h 直接执行。
