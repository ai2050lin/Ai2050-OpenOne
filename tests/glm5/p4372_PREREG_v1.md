# P4372 PREREG v1 — rand 塌缩类的坐标决策规则检验（2026-12-16 22:34 冻结）

## 1. 背景

P4370 判 RANDDRIFT_STATE：rand 方向塌缩类与逐句 delta 符号（P1）、
U_src 投影主轴+符号（P2）均无关，机制开放。本相位检验第三族假设：

**H_COORD**：塌缩类由「基线状态坐标 + 注入位移」在 U_src 坐标空间
中相对类原型的位置决定（联合三轴坐标决策，非 P2 的单轴 argmax）。

## 2. 材料（全部冻结，零 GPU）

- P4370 raw：ks/kd、{si}:r{k}_am（8 方向×4 步，γ=8）。
- P4338 states_{model}_step{si}.npz：Hr（156×d，步匹配基线）。
- P4314 states + M314.build_pairs：6 个有向 pair_mu（类对轴构造
  =P4367 口径）。
- P4369 raw：ax{j}_c{c}_am（规则效度锚）。
- 方向重建：u = Q[0]/||Q[0]||，Q = orthonormal_rows(
  default_rng(43700+si*100+k).standard_normal((3,d)))（P4370 同构）；
  位移 = C_DOSE(8.0) × D0MED_REF（qwen 733.93 / gemma 12283.86）。

## 3. 规则（参数自由，先冻结后跑）

- 原型：p_c = mean(U_src 坐标) over {i: ks_i==c}，基线取 step0 Hr。
- **P3a**（投影最大）：x_i = b_i + s（b_i=步匹配 Hr 坐标，s=位移的
  U_src 坐标）；pred = argmax_c x_i·p_c。
- **P3c**（最近原型）：pred = argmin_c ||x_i − p_c||₂。
- 效度锚（规则有效性门，非假设门）：同一规则应用于 P4369 ax{j}_c4
  臂（x 坐标 = b + c·λ²·proj_j·e_j），池化逐句准确率 ≥ 0.6 →
  规则有效；< 0.6 → 规则失效，假设检验作废（判 RULE_INVALID）。

## 4. 门

- G_COORD：rand 臂池化逐句预测准确率 ≥ 多数类基线 + 0.10 →
  COORD_PREDICTS（塌缩类由状态坐标几何决定）；否则 →
  COORD_FAILS（机制保持开放，登记第三族否定）。
- 附记：逐方向主导类预测准确率、P3a/P3c 双规则、双模型。

## 5. 判决映射

- RULE_INVALID：效度锚败（两模型任一）。
- COORD_PREDICTS_{model}：主门过。
- COORD_FAILS_BOTH：双模型主门败。
- MIXED：单模型过。

## 6. 纪律

- 全零 GPU；report 含逐步全表；selftest 含方向重建确定性陷阱、
  pair_mu 反对称陷阱、可分原型代数陷阱。
