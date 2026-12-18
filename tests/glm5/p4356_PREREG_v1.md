# P4356 PREREG v1 — 幅度/剂量偏相关分解（ds 分层）

## 查重
P4353 登记「轴级独立贡献未做偏相关分解」为严格审视 2；本相位为其闭环。ds 分层方法与 P4342（base 边际分层）同类但变量不同。无重复。

## 冻结输入
同 P4353：`p4338_gen_rule2/states_{model}_step{si}.npz`、U_src/U_F3、kw_stat（P4353 修正版）。

## 设计
- 协变量 ds=‖D@U_src.T‖（行级总剂量），按四分位分 4 层（steps1-4 池化分层，P4342 同法）
- 每层内：|v_ax0|（qwen 主检轴）对 kd 的 KW + perm p（层内行内置换）
- qwen 主对象（P4353 CARRIES_KD），gemma 对照（NOT_CARRIER，预期层内不复活）

## 判决树
- qwen ≥2 个层内显著（p<0.05）且各层符号方向一致 → **AMPLITUDE_INDEPENDENT**
- 全层不显著 → **AMPLITUDE_DOSE_SHADOW**（P4353 qwen 判决降级）
- 中间（1 层显著/方向不一）→ **PARTIAL_INDEPENDENT**
- 内标：池化（未分层）KW 必须复现 P4353 显著性，否则 INSTRUMENT_FAIL

## 严格审视预登记
1. 层内样本 ~39 行/层×4 步池化 ~156/4=39…实际池化后每层 ~97 行（156×4/4 减 valid 除外前全行）；功效有限， eps2<0.02 记弱。
2. ds 层与 kd 可能已相关（生成步剂量随 kd 系统变化）——分层不能完全消除混杂，报告层间 kd 分布。
3. perm 同行内置换局限。

## 预算
零 GPU，<5 min/模型。
