# P6Z_READ_DECODE_PREREG_v2

Phase 3935 — P6z read 五 head 输出解码（v2：折构造修订）。

## v1 缺陷（main 后发现，v1 main 判决作废）
- fact 奇偶折与 place 完全共线（fact=k=16s+4a+p ⇒ 奇偶≡p 奇偶）：place 训练/测试类不相交（公园/商店 vs 学校/医院），质心空类 → place acc 0.0 系伪影。
- v1 中心化用全体样本均值（含测试折）——折间均值差泄漏；subj/act 预测全部坍缩到单一类=折间共同分量主导（post-hoc 线索：**read 几何由 place 组轴主导**——测试折（学校+医院）向量整体偏离训练折（公园+商店）质心）。

## v2 修订
- **分层折**：按 place 分组、组内 round-robin 交替分配 train/test——每折含全部 4 place（各 8）×4 subject×4 act；seed 固定不改（确定性交替）。
- **折内中心化**：均值仅由 train 折估计，应用到 train/test——消折间均值差泄漏。
- 其余设计（read 向量、head 集、目标、置换、门）不变。

## 判决（不变）
- V1 CONTENT-TARGET:<family>：STD 臂某目标 5HEAD acc ≥RAND5+0.15 且 p<0.05；否则 NO-DECODABLE-CONTENT。
- V2 STRUCT-LOCKED：STD 最佳 ≥ INV+0.15；否则 STRUCT-UNLOCKED。
- post-hoc 描述：place 轴主导性（v1 坍缩现象）在 v2 折下复验（place acc 应显著高于其余——若 read 主要承载地点语境）。
