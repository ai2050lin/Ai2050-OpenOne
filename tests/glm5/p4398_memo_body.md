## Phase 4398 — DC2 TEAR ROW GEOMETRY（TEAR_VACUUM_COLLAPSE）

- 日期：2026-12-17 00:28 ｜ GPU：零（全冻结 raw 复用） ｜ 判决：**TEAR_VACUUM_COLLAPSE**
- PREREG：`tests/glm5/p4398_tear_geometry_PREREG_v1.md`（sha256 前缀见 report）
- 脚本：`tests/glm5/p4398_tear_geometry.py` ｜ 产物：`tests/glm5/result/p4398_tear_geometry/`

### 结论

P4394 v1.2 早步 regime 机制化定案：**dc2 行 sumM g8 step1 逃逸落类 0 = 真空塌缩
（vacuum collapse），非两拉力向量和垂直分量、非类 0 吸引子**。机制=push 拉力压死
类 2 端点、delta 内容拉力压死类 1 端点，两拉力互毁对方端点，类 0 作为基线旁观者
相对胜出——类 0 无定向正拉力（与 P4394 pushM dc0 行 0/208 非吸引子自洽）。

### 四门（全过）

- G-OPPOSE（互毁符号）：esc 行 Δpush_2<0 且 Δdelta_1<0 份额 **1.0000** ≥0.9（n=47）
- G-ADD-FAIL（加法外推否证）：esc 行交互项 e_0>0 份额 **0.9149** ≥0.8
- G-KS-STRAT（基线余量豁免）：step1 逃逸率分层 ks0 **0.9231** / ks1 **0.0** /
  ks2 **0.8846**（各层 n=26）——ks1（基线读数恰为 push 端点类 1）完全豁免
- G-CTRL-SAME（同向对照）：sumP g8 dc2 行逃逸率 **0.0** ≤0.05，分布 [0,0,78]
  全落类 2（push+delta 同向零撕裂，结构性对照）

### 锚（全过）

A1 esc_n=47；A2 ks 分布 [24,0,23]；A3 sumP 分布 [0,0,78]；A4 e_0 round4 中位
3.1250。

### 关键定量（S 表，registered）

- 交互谱：esc 行 |e| 逐类中位 step1 [3.12, 5.88, 7.02]——加法外推失效幅度端点
  类大于类 0
- 真空构成（S5）：esc 行 add0=Δpush_0+Δdelta_0 中位 **−5.50**（定向预测类 0 应
  降 5.5）vs Δsum_0 实际中位 **+0.44**——定向压制被交互抬升补偿，类 0 近乎原地
- step2 衰减（S1）：G-OPPOSE/G-ADD-FAIL 维持 1.0/1.0，G-KS-STRAT 衰减至
  {0.8077, 0.0769, 0.3462}——ks2 豁免失效=结构随步衰减（晚步 regime P4394 一致）
- g4 剂量（S2）：G-OPPOSE 1.0、G-ADD-FAIL 0.9434 维持
- 单臂参照（S3）：esc 行 pushM 臂 top1 全落类 1（47/47）、delta 臂 23 落 0/24 落 2
  （step1 delta 半数行自身落 0=内容拉力弱行）；幸存行 delta 命中 29/31

### 方法学

- **同义反复守卫**：G-BYST 候选口径「端点压制净额 ≤ −基线领先」经核查是
  argmax=0 的代数重述（逃逸定义蕴含），弃用；机制门必须非平凡（信息增量>0）
- **交互项分解纪律**：logits 域四项分解 e=Δsum−Δpush−Δdelta 的有效性依赖
  P4387 读出态级加法可交换（rmsnorm 非线性全部进 e）；e 是加法外推失效幅度
  非独立物理量，禁机制级过度解读
- toy selftest 两次抓出 toy 数据自相矛盾（恒等式漏 +b 项、ks 分层 toy am/ksg
  组合不满足待验断言）

### 理论接口

律 2 v3.18 ⑧‴++逃逸双 regime 措辞可精化：早步 dc2 撕裂=「真空塌缩」——
端点互毁+旁观者相对胜出，类 0 逃逸是**相对真空**非正拉力；基线余量深度
（ks 分层）=豁免条件，与 P4390 mep 阈控（τ=4 描述性分割）同族：幸存=
基线读数 margin > 对端压制净额的连续竞争，无真实阈值。
