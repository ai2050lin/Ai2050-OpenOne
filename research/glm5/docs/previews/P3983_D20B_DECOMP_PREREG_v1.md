# P3983 / D20b 预注册：偏离 act/up 分量分解 + OPEN5/GAIN3 分钳 + 剩余 31% 定位 (v1)

- 取号：2026-12-11 22:34:32（memo_phase next，phase=3983）
- 模型：GLM4-9B（本机 CUDA）；材料 NEUTRAL 全量 32 条（smoke 前 6 条）
- 背景：3982 定案镜像罚载体=L38 TOP16 输出对基线的偏离（FU16 消罚 69.4%；FUrand 中性；FU8 升罚=补偿）。未解：①偏离由 act 变化还是 up 变化驱动；②开启/增益两群谁承载伤害；③剩余 ~31% 在哪。

## 臂

锚（4）：NAT / KO16@L4 / ZERO / MI@1。

Part1 分解（capture 2 + CPU）：NAT 与 MI@1 各捕获一次 L38 pre-MLP h（32×hidden），离线 hh = silu(h@Wgᵀ)⊙(h@Wuᵀ)，Δhh = hh_inj − hh_nat 恒等拆分：
- act 项 = (act_inj−act_nat)⊙up_nat；up 项 = act_nat⊙(up_inj−up_nat)；交互项 = (act_inj−act_nat)⊙(up_inj−up_nat)。
- 按 CLAMP8/OPEN5/GAIN3 三群报告各项 L1 占比（描述性）。校验：三项之和 ≡ Δhh（逐位恒等式，selftest 覆盖）。

Part2 分钳（2）：MI@1 + FOPEN（钳 OPEN5 hh 回基线）、MI@1 + FGAIN（钳 GAIN3 hh 回基线）。
- **G-P2（伤害通道）**：FGAIN 消罚率 ≥ 15%（3 单元承担 ≥15%）且 > FOPEN 消罚率。败 → 伤害均匀分布或 OPEN5 主导，按数据改述。

Part3 剩余 31% 定位（2）：KR38=MI@1 + KO@L38 rand16（双位点：ko_layer=4/top16g + ko_layer2=38/RAND16 + off@36）；KR38c=MI@1 + KO@L38 (TOP16∪RAND16)。
- **G-P3（rand 参与）**：KR38 总消罚率 − FU16 消罚率（69.4% 基准）≥ 10 个百分点 → rand 群承载剩余罚的可观部分（≥10%）；<5 个百分点 → 剩余在直读/其他层，rand 群排除。
- CLAMP8 分钳 FU8 已测（+0.18），不重测。

## 判据

- **G-A（锚）**：|d(KO16)−(−0.1078)|≤0.02；|d(MI@1)−1.7942|≤0.15；|loss(ZERO)−loss(KO16)|≤0.02。
- G-P2、G-P3 如上；Part1 描述性。

## 分支语义

- G-P2 过 + Part1 显示 GAIN3 偏离以 up 项/交互项为主 → 伤害通道=增益群 up 驱动偏离；补偿群（CLAMP8）act 关闭受保护。
- G-P3 过 → 放大器单元集从 TOP16 扩到 TOP16+rand16（3976 敏感清单为 49.2% 口径下的子集）；败 → 直读路径（3975）承担剩余，单元级分解收口。

## 纪律

~11 次批量调用，main ≈ 6-10 min（<3h）。门写比例。smoke 后固定动作=臂清单判据核对预注册+数字审计（对照组逐位比对+分解恒等式校验）。修订限 smoke 后 main 前，记入本文件。
