# P4378 PREREG v1 — rand 双峰残差三因子分解（零 GPU）

## 动机
P4372 发现 rand 方向坐标规则正确率逐方向双峰（0→0.99）；P4375 排除方向几何特征族（NO_GEO_PREDICTOR）。登记残差三候选：基线位形 / 读出非线性 / 原型偏差。本相位对三候选各自设门直接检验。

## 数据（全冻结，零 GPU）
- P4370 raw：`{si}:r{k}_am`（8 方向×4 步逐句 argmax）；ks/kd。
- P4338 states：`states_{model}_step{si}.npz` 的 Hr（基线态）。
- P4342 base npz：valid 掩码（base argmax==ks）。
- P4372 report：rule_mode（qwen=proj / gemma=near）与 step0 原型构造。

## 三因子定义
- **F-NLIN（读出非线性）**：基线态上线性原型规则的 argmax（pred0）与模型基线 argmax（==ks，valid 行）的一致性 lin_ok。若规则在基线就与模型读出分歧，注入后的规则预测天然不可信。
- **F-BASE（基线位形）**：基线线性分数字 margin0（top1−top2）四分位；位形越贴近边界，小幅坐标位移越易改写读出。
- **F-PROTO（原型偏差）**：原型用 step0 冻结；逐步重算原型（各步 valid 行）后规则正确率变化 = 原型陈旧度贡献。

## 门（判决映射，预注册）
- **G-NLIN**：句级 acc|lin_ok − acc|lin_bad ≥ 0.15 **且** 方向级 Spearman(dir_acc, frac_lin_ok) ≥ 0.5 → BIMOD_NLIN。
- **G-PROTO**：per-step 原型下 coord_acc 增益 ≥ +0.10 → BIMOD_PROTO。
- **G-BASE**：margin0 四分位正确率单调跨度 ≥ 0.15 → BIMOD_BASE。
- 多门过：按 NLIN > PROTO > BASE 优先定主因；全败 → BIMOD_UNRESOLVED。

## 锚
- 复算 step0 原型与 P4372 rule_mode 下 pooled coord_acc、margin，与 P4372 report gate['coord_acc']/['margin'] dev ≤ 1e-9（同代码路径重放）。

## 陷阱（selftest）
1. lin_ok 在 toy 数据（3 类原型可分）应=1.0；
2. margin0 四分位边界单调性（sorted b 严格递增）；
3. per-step 原型重算在单步 toy 上与手算一致。
