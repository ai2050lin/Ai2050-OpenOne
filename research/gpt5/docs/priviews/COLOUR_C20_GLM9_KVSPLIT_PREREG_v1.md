# COLOUR_C20_GLM9_KVSPLIT_PREREG_v1

Phase 3822 | GPU（GLM-4-9B，kv_bf_glm9 层流引擎） | 单模型单快照 | 材料=C15/C18 生成器同 seed 逐位复用

## 问题（C18/C19 遗留裁决）
C18 判 CHAIN2-RESOLVED-MIXED-WINDOWS（E2 线索 E+1）：share_T=0.4844（blockT 近全灭）但 **share_R2=0.0078**（rel2 keys 阻断零效应）。结论当时限定为「rel2 keys 不在答案寻址路径」，未排除 **rel2 经 value 路径参与**（attention 可读其 values 而不依赖其 keys 的可见性——mask 遮 keys 不遮 values）。C20 用 keys/values/kv 三模态分离阻断直接裁决。

## 设计（10 臂 × 64 三元组 × 2 帧 = 1280 行）
- 行为锚 4 臂：base / direct2 / chain1 / chain2（与 C18/C19 逐位可比，锚门 chain1≥0.50、chain2≥0.50、direct2≥0.60、base≤0.30）。
- teach 全深度三模态：blockT-keys（=C18 blockT 复现锚，份额 0.4844）/ blockT-values / blockT-kv。
- rel2 全深度三模态：blockR2-keys（=C18 blockR2 复现锚，份额 0.0078）/ blockR2-values / blockR2-kv。
- 干预实现：keys=attention 掩码遮列（C18 shim 原样）；values=qkv 输出后被遮位置 v 行置零（keys 保持可见）；kv=两者。
- 全部臂全深度（L0-39），无窗口化臂；接线门统一 `_off==0 ∧ _in>0`（吸取 C18 round1 键名契约教训）。

## 门序与判决分支（形状判据，禁绝对差阈值之外的解释）
1. TECH-FAIL（技术门）/ LEAK-DETECTED（base>0.30）
2. NULL-CONTROL-ABSENT：direct2<0.60
3. CHAIN1-LOW：chain1<0.50
4. CHAIN2-LOW：chain2<0.50（C18/C19 锚 0.5625）
5. **TECH-FAIL（values shim）**：share_Tv = chain2−blockT-values < 0.10 —— v 置零必须有行为效应，否则干预无效（阳性对照硬门）
6. **REPLICATION-FAIL**：share_T<0.10 或 share_R2k>0.03（C18 锚 0.4844 / 0.0078 漂移）
7. **VALUE-PATH-CONFIRMED（E2 线索 E+1）**：share_R2v≥0.10 —— rel2 经 value 路径参与答案寻址
8. **REL2-ABSENT-ADDRESSING（E1 剖面）**：share_R2v<0.05 且 share_R2k<0.05 —— rel2 keys+values 双零效应，H1 单解引用强化
9. **MIXED-PARTIAL（D16）**：其余（含 share_R2v∈[0.05,0.10) 或 kv/keys/values 非加性）

## 副报（无硬门）
rebind 位写穿剖面（同 C18 定义）；blockT-kv/blockR2-kv 与单模态和的交互（非加性如实报告，D15 精神）；三位置投影轨迹（D25 全剖面）。

## 混淆与对策
- values 置零引入分布偏移：由门 5 阳性对照把关（同 shim 下 keys 臂与 values 臂应双双有效）。
- blockR2 阻断同时移除 B 线索与 C 的上下文第二键（与 C18 相同混淆，如实并列）。
- 伪词键碰撞、地板泄漏：同 C18 捕获机制。

## 功效
n=128/臂；share MDE≈0.10（D19/D23）；share_R2v 门 0.10 power>0.90（单侧，参照 C18 同 n）。1280 行估单段 ≤24 min，CAP=2400s。smoke=rehearsal 全 10 臂（门全 exercised）。

## 止损
单轮判决；若 TECH-FAIL(values shim) 则修 shim 形式（均值替换/降幂）后按 freeze 纪律重走链，不调阈值。
