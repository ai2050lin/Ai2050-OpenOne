# COLOUR_P2C_PYTHIA_OSCMECH_PREREG_v1（Phase 3820）

## 目的
P2b 发现全程振荡（24 谷）且振荡载体=沉默率（corr 0.91）。判别谷点能力崩溃的机制：**FORMAT-DRIFT**（KV 完好，问句格式先验漂移导致输出位错乱/沉默）vs **PATH-BROKEN**（KV 写入或读取通路断裂）。纯剖面+logit 对照，无干预（E1 剖面级，不占 E 账本）。

## 关键结构约束（决定设计）
direct 臂答案在 prompt 中**明示**（s_dir 陈述 B 的颜色）——direct 崩溃=明示抄写失败，不涉 KV 检索；**chain1 才是真 KV 解引用**（B 的颜色只存在于教学句）。主判据用 chain1。

## 材料
与 P2b 逐位一致：import P2b 模块复用 build_cases/gen_pseudowords（seed 2026120818，32 对，R-MET-55）。

## checkpoint 选取（预注册，禁改）
谷：step96000（0.0625）、step101000（0.0938）、step103000（0.0625）；峰：step104000（0.625）、step106000（0.875）；锚：main（0.875）。共 6 点。

## 臂（每 ckpt × 32 对）
1. **chain1-std**：P2b 原 chain1 prompt，贪心 4 步首色词 → acc（复现锚，应与 P2b 逐位一致）。
2. **chain1-cont**：续写格式 `The {A} is {col}.\n{filler}\nThe {B} is` → 贪心 4 步首色词 → acc。B 的颜色未陈述，仍需解引用；只换输出格式。
3. **direct-std**：P2b 原 direct prompt → acc（明示抄写对照）。
4. **teach-effect**（logit 剖面）：chain1-std prompt 有/无教学句两版，末位 margin(taught 色 id 集 max − 其余 10 色 max) 之差。正值=教学句颜色信息到达答案位（KV 通路存在的行为级证据）。

## 判据（形状判据）
- **VALLEY-FORMAT-DRIFT**：谷点 chain1-cont ≥ chain1-std + 0.15 且谷点 teach-effect 中位数 > 0。
- **VALLEY-PATH-BROKEN**：谷点 teach-effect 中位数 ≤ 0（信息未到答案位）。
- **MIXED**：其余。峰点+main 作正向锚（teach-effect 应>0，chain1-std 与 P2b 逐位一致，否则 TECH-FAIL）。
- 副报：各臂 None 率剖面（沉默是否随格式恢复）。

## 门序
①材料 roundtrip；②main 锚：chain1-std=0.2188、direct-std=0.875 逐位=P2b；③teach-effect 计算：无教学句版 margin 与 base 组先验一致性抽检。

## 预算
6 ckpt × 32 对 × ~4 prompt × ≤4 步前向，CPU <10 分钟。n=32 MDE≈0.17，判据幅度 0.15 与之匹配（谷点绝对水平极低，等价判别力足够）。

## 止损
门 FAIL 即 TECH-FAIL，不修材料；脚本 bug 修复重跑（计分与材料定义冻结）。
