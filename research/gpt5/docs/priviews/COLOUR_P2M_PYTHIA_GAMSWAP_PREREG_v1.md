# COLOUR_P2M_PYTHIA_GAMSWAP_PREREG_v1（Phase 3832，参数干预家族 D12 第 1/3 轮）

**日期**：2026-12-08 18:08（CPU 轨道）
**问题**（P2l 协同必要定案后的干预面，「几何≠计算」第八问：控得住吗？）：γ 单侧替换能否**可预测地移动发射行为**？final LN 参数不在 forward 路径（只影响 logits），γ/β 替换后 logits 可由缓存激活+手动 final-ln 精确重算——干预实验零近似。

## 设计（冻结）
- **材料**：chain1 32 案例；base ckpt：VALLEY={step96000, step101000, step103000}、PEAK={step104000, step106000}（P2b chain1 acc 谷/峰，frozen6 子集）。
- **干预对**：治疗对=谷→峰 6 对（γ←γ_peak）；破坏对=峰→谷 6 对（γ←γ_valley）。
- **臂**（per 对）：
  - `gamma`：γ←target，β/W_U 保持 base——纯 γ 位移；
  - `gammabeta`：γ、β←target，W_U 保持 base；
  - `self`（恒等对照，per base 1 次）：全 base 参数，逐位==base acc；
  - `shuffle`（破坏零分布，per base 5 seeds）：γ←维度随机置换（β/W_U base）。
- **行为终点**：干预版多步贪心（每步 forward 取最后 block 输出 x，logits=ln(x;γ,β)@W_U，argmax；≤4 步；与 P2b greedy_color 同轨迹语义）acc==pred taught 率。
- **主终点**：治疗对 Δacc=acc_swap−acc_base 的分布（6 对）；破坏对对称性；shuffle 零分布（15 样本）幅度。
- **副报**：单步 gap 解析位移（ln 口径 dW=base best_c）；gamma vs gammabeta 臂差；发射位 argmax 分布变化（'\n' 率）。

## 技术门（fail-fast）
1. roundtrip 32/32；2. base 发射位单步 argmax 锚 == P2g（所用 5 ckpt×32）；3. **base acc 锚**：5 base ckpt 多步 acc 的 ok 数逐位 == P2b scan_results chain1；4. self 臂 acc 逐位 == base acc；5. 单步 ln 重组恒等式：手动 logits == 模型 logits（每 base 每案第一步 <0.05）。

## 判决树（按序，D10 判据=分布形状+零分布倍数，禁绝对差阈值）
1. **TECH-FAIL**：任一门失败。
2. **GAMMA-THERAPY（E2）**：治疗对 Δacc ≥0 达 6/6 且治疗均值提升 ≥2×shuffle p95，且破坏对 ≥4/6 下降（对称）——γ 单侧替换可控发射行为（「控得住」首个参数级证据）。
3. **GAP-MOVES-ACC-FROZEN（E1）**：治疗对 |Δacc| ≤ shuffle p95（含全 0）——单步 gap 解析位移存在（恒等式保证）但行为不动；色词先验/激活内容主导发射。
4. **PARTIAL（D16）**：单向达门反向不达（不对称）。
5. **MIXED（D16）**：其余。

## 用词约束
E2 干预=**线索**（D10）：γ 替换是参数级干预，正向结果只证「γ 位移与行为位移在线干预下耦合」，不证训练中机制；多步贪心轨迹随干预变化（后续步激活重算，非冻结激活外推）。去重重启混淆并列。
