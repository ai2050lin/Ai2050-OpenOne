# P6H_ISA_SEEDREP_PREREG_v1 (Phase 3914)

## 目的
树几何（TREE-ROBUST-V2，3909 定案暂定）的独立材料复现——P6c 协议在新词表
（第二套 4 L2 组 × 4 L1 类 × 4 实体 = 64 新实体，与 3907 词表零重叠）
上重跑。这是「暂定候选 → 正式候选」的最后一关。

## 材料
- 新词表 seed=39141 语义域：动物/交通工具/食物/家具，结构同 P6c
  （4 组 × 4 类 × 4 实体，实体均真实类成员，人工校验常识）。
- fewshot 换新例（章鱼/台灯），与两套词表均不重叠。
- floor / r_L1 门沿用 3907 冻结值（FLOOR_GATE=0.85, R_L1_GATE=0.05）。

## 统计与门（先固定后跑）
- θ_min 秩截断口径 + parent_axis_and_within_g + 组内对比谱（SVD top-3）
  组间平面主角度——全部机器复用 3907/3909 冻结实现，不改实现。
- 零分布 N=20000，双 seed（39142 / 39143），θ 与 full_cross 双统计量。
- **v2 门（3909 冻结）**：TREE ⟺ θ_obs ≥ n95+5° 且 p_θ<0.01；
  CROSS-SUPPRESSED ⟺ cross_obs < cross_null5。双 seed 独立判定。
- 组间平面沿用 3907 门（min pairwise ≤ null5）。
- L4 carrier arms（TRUE/WRONG/RAND，尺度锚定）沿用 3907 门
  （CARRIER_GATE=0.30, CONTENT_MARGIN=0.15, ONSET_GATE=0.10）。

## 判决空间
- FLOOR-WEAK / READOUT-ABSENT（沿用 3907 早退门）
- TREE-REPLICATED ⟺ 两 null seed 下 v2 门均 TREE ✓ 且 CROSS-SUPPRESSED ✓；
  TREE-NONREPLICATED ⟺ 任一 seed θ 门失败；CROSS-NOTSUPPRESSED ⟺
  θ 双过但 cross 次级失败；SEED-FRAGILE ⟺ 两 seed 不一致。
- PLANES-DISTINCT / SHARED-PLANE；EARLY-CARRIER-CONTENT / EARLY-SCALE-ONLY。

## 升格条款（预注册承诺）
TREE-REPLICATED 且 PLANES-DISTINCT 且 EARLY-CARRIER-CONTENT
→ 两层树几何从「暂定候选」升「正式候选」写入综合（模型/域边界不变）。
任一失败 → 保持暂定并记录失败轴（材料依赖 vs 统计功效）。

## 冻结与执行
- 脚本 tests/gpt5/p6h_seed_replication.py（freeze 后 .bak + sha256）。
- selftest（合成树 v2 门断言 + 材料计数 + fewshot 重叠断言）通过后
  smoke（2 组×1 实体/类, n_perm=500）→ main（GPU 后台）。
