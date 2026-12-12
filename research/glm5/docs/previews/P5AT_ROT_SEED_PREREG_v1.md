# P5AT_ROT_SEED_PREREG_v1 (Phase 3917)

## 目的
P5as（3912）ROT-CONTENT-DUAL|DOMAIN-DISTINCT 的 seed 稳健性：协议不变
（偶训练/奇测试 held-out、错配行+常数基线、kernel ridge），换新材料
seed 重新捕获+评估，双 seed 一致方可维持。

## seed 对
- seed A（3911 系材料，P5as captures.npz 离线复用，mismatch rng off 0/1）
- seed B（39171 算术 / 39172 检索，GPU 重新捕获，mismatch rng off 2/3）

## 门（先固定后跑，全部沿用 3912 冻结定义）
- rot ⟺ r2_oos_lin > r2_const + 0.05 且 r2_oos_lin > r2_mismatch + 0.05。
- DOMAIN-DISTINCT ⟺ 双域 rot 时算子子空间 min 主角度 > 60°。
- **SEED-ROBUST-DUAL** ⟺ 两 seed 判决串一致且均为 ROT-CONTENT-DUAL|
  DOMAIN-DISTINCT。
- **SEED-ROBUST-SINGLE** ⟺ 两 seed 判决串一致但仅单域 rot（记录哪域）。
- **SEED-FRAGILE** ⟺ 两 seed 判决不一致（记录分歧轴）。
- MACHINERY-FAIL 备用（如新 seed 出现 r2_lin≈1.0 插值特征——不应发生，
  held-out 协议对 n<d 有 gap 判据保护）。

## 意义
ROBUST → 综合④（L37-38 主动旋转、双域、算子分立）升 seed 稳健定案。
FRAGILE → ④降级重审（材料依赖或统计功效不足）。

## 冻结与执行
- 脚本 tests/gpt5/p5at_rot_seed.py（freeze 后 .bak+sha256）；机器
  import p5as_rot_heldout（capture_last/heldout_eval/fit_ridge/oos_r2），
  不复制不改。
- selftest（合成种植线性映射 seed 间一致+噪声 seed 间一致）→ smoke
  （n=24）→ main（GPU ~12 min）。
