# P4288 PREREG v1 — NULL_CALIB_BOOTSTRAP 奇异方向双 null 校准 + 跨句式 bootstrap CI

冻结时间：2026-12-16 05:24（main 执行前冻结）。全零 GPU；输入=P4287
singdir.npz（Vt4/U4/S/Wd/actT1/actT2/top256/common）+ P4285 neurons.npz
（cos_l39/order_l39/w_neuron）+ P4287 report（对序）。

## 背景（P4287 登记）

A1 观测 r_k=Wd@Vt[k]（全 13696 稠密复合）vs null=随机 64 支撑集复合——
稀疏度不匹配，定量倍数（4.7× 等）口径敏感。A2 T2=0.789 距 ROBUST 门线
0.8 差 0.011，无 CI。

## 臂

- **A1 双 null 重评**（k=0..3，不改动观测值）：
  - null-SF（主口径）：r=Wd@(Vt[k]⊙σ)，σ=随机符号向量（保 Vt[k] 幅度
    分布与稀疏结构、破与 Wd 列几何的系统对齐）；2000 次（seed 4288+k）。
  - null-DENSE（副口径）：v~Uniform(S^{inter-1}) 稠密随机单位方向，
    r=Wd@v；2000 次。
  - 判据 G-NULL：max_c |cos(r_k,μ_c)| > null-SF q999 → 维持 ALIGNED；
    两 null 均超=强支撑；仅 64 支撑 null 超（P4287 原口径）=口径脆弱。
- **A2 bootstrap CI**（pair 层重采样，B=500，seed 4288）：
  - T1/T2 frac_fdr CI：重采样 kept 对（有放回 184）→ 重算 top-256
    sign-flip FDR（n_perm=1000 内层，fdr≤0.05）→ frac 分布 → CI95。
  - T0-T1 / T0-T2 top256 相关 ρ CI：同重采样对集。
  - 判据 G-CI：T2 CI95 下界 ≥0.8 → T2 升 ROBUST（升级须两条件：
    下界≥0.8 且 T1 下界≥0.8）；T1 下界 <0.8 → T1 降级复核。

## 判决模板

`NULLCAL_{SF_CONFIRMED|SF_WEAK}_CI_{T2_UP|T1_HOLD|BOTH_HOLD}`
（verdict 两段组合；SF_CONFIRMED=四模式在主口径下仍 ALIGNED≥3/4）。

## 风险登记

- 内层 perm 1000 次（原 2000）——bootstrap 内可承受，FDR 阈值分辨率
  ~1e-3，对 frac 影响登记。
- 符号翻转 null 保留 Vt[k] 自身谱内结构（若类轴信号藏在幅度谱而非符号
  对齐，SF null 会保守）；两 null 并行缓解。
- bootstrap 的 FDR 复算依赖同一 top-256 集合（不重选神经元）——
  神经元选择不确定性不在 CI 覆盖范围，登记。
- 全部结论限 glm-9b + T0/T1/T2 材料系。

## selftest 陷阱

符号翻转保幅度断言；bootstrap 有放回对齐（common 序）；FDR 复算确定
性（同 seed 同结果）；Uniform 球面抽样正确性；常数输入 CI 退化。
