# P4314 PREREG v1 — M2 前哨：同维度子空间充分性竞争（qwen/gemma）

冻结时间：2026-12-16 13:55（CST）。模型：Qwen3-14B → gemma-3-4b-it（串行）。

## 1. 命题（P4298/M2 最小性的 PCA/RAND 前哨）

P4312 已证构型子空间（k 槽 3 轴）干预满翻转。最小性前哨问题：**该特异性是
「关系坐标」特有，还是任意大方差/高幅子空间都有？** 同维度（3 轴）子空间
竞争直接分离：
- 若 PCA3（delta top-3 主轴）也满翻转 → 最小性败给「方差大小」解释；
- 若 RAND3 也满翻转 → 特异性崩（装置泄漏）；
- 若仅 CONF3 满 → 构型坐标=最小充分表征（M2 主体胜出前哨）。

## 2. 材料（全部复用 P4312 冻结）

- 1248 句对/模型（3×2 类对×16 句式×13 实体）；S=span{mains_k[LAST,1:4]}。
- 状态采集同 P4312 口径（LAST 层 block 后末位），**采集后 H_r/H_d 落盘 npz**
  （本相新增：后续子空间臂零 GPU 重放）。

## 3. 臂（同维度 3 轴，swap 口径=P4312 CONF 臂）

- CONF3：h_rec + P_S(delta)，P_S=U^T U（U=GS 正交化 3 轴）。
- PCA3：delta 矩阵（1248,WIDTH）SVD top-3 左奇异轴张成子空间 P_PCA，swap。
  登记：PCA 轴由全 delta 求得（含类间结构，非 leave-one-out）——若 PCA3 满
  翻转，补 LOO 版本再判。
- RAND3：随机 3 正交轴（固定 seed 4314），swap。
- FULL：整态 swap（P4143 口径，上界参照）。

## 4. 门与判决

- 门 G-MIN：CONF3 翻转率 − max(PCA3, RAND3) ≥ 0.30（构型特异性显著）。
- 模型级判决：MINPASS（CONF3≥0.70 且差≥0.30）/ MINFAIL（PCA3 或 RAND3 亦
  ≥CONF3−0.10）/ INCONCLUSIVE。
- 合取：M2PRE_PASS（两模型 MINPASS）/ M2PRE_PARTIAL / M2PRE_FAIL。
- FULL 翻转率登记为上界（预期 ≈1，P4143 复刻）。

## 5. 已知局限（预登记）

- PCA3 轴由同一批 delta 求得（in-sample）；CONF3 轴来自冻结 mains_k（独立
  于本批 delta）——严格说 PCA3 是「方差大小解释」的最强臂，若它不满翻转则
  该解释被否定；若满翻转需 LOO 复核（已预登记）。
- delta 含词面成分（donor 类词 token），PCA3 可能主要捕获词面方向——这正是
  竞争的一部分（词面方向是否足以翻转）。
- SAE 特征基线不在本相（字典配置提案另立）。

## 6. 脚本

tests/glm5/p4314_m2_subspace_race.py --model {qwen,gemma}；raw 先落盘。
