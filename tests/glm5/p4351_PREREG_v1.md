# P4351 PREREG v1 — U_F3 基符号衰减复核

## 查重
P4350 只用 U_src 基；U_F3（P4322 冻结）作基的符号-kd MI 无先例。无重复。

## 冻结输入
- `result/p4338_gen_rule2/states_{model}_step{si}.npz`（同 P4350）
- `result/p4322_f3_subspace/raw_{model}.npz` 的 `U_F3` (3,W)（冻结引用）
- 主检轴=U_F3 的 3 根轴全部报告（无预选主轴；判据用「任一轴显著」）

## 假设与判据（P4350 严格审视 1）
- 若 U_F3 基下 gemma step1-4 符号-kd MI 存活（≥2 步任一轴 p<0.05 且 MI≥step0 的 30%）→ 衰减=U_src 几何偏移假象（DECAY_BASIS_ARTIFACT）。
- 若同样衰减（全部 p≥0.05 或 MI<step0×0.3）→ 编码被生成过程真摧毁（DECAY_CODE_DESTRUCTION）。
- qwen 平行报告作对照（预期存活，若也衰减则推翻「qwen 保持」的基稳定性解读）。

## 严格审视预登记
1. U_F3 与 U_src 张成子空间可能高度重叠（主角度未知）——报告两基 Gram 谱作解释上下文，不作门。
2. 判据 MI 阈值 0.3×step0 为预注册固定值，禁事后调整。
3. 内标同 P4350：step0 任一轴 p<0.05 必须 PASS，否则 INSTRUMENT_FAIL。

## 预算
零 GPU，<5 min/模型。
