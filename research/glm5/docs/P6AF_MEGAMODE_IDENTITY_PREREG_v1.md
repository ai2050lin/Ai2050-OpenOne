# P6AF_MEGAMODE_IDENTITY_PREREG_v2（Phase 3941）

日期：2026-12-11 04:25（v1）；04:40 v2 修订 ｜ 模型：GLM4-9B ｜ 材料：p6x.true_material（TRUE_L1 64 行，A=p6c / B=p6h 双词表）＋ISO 孤立词
脚本：tests/gpt5/p6af_megamode_identity.py ｜ 结果：tests/gpt5/result/p6af_megamode_identity/

**v3 修订注记（freeze4，launch 前）**：smoke3 后探针定位第二个机器 bug——左填充下答案位
=绝对槽 width-1，v2 的 ap=width-len-1 落入 pad 区导致 z 全零（V4 全 0.0 即此伪象）；
同公式证实存在于已落盘的 p6z.forward_z（3935），其 Z 实际读 head=(width-len-1) 的全部
位置。P6af 改 ap=width-1（v3）；P6z 复审仍列 3942。v2 修订内容不变。

**v2 修订注记（launch 前，非数据驱动改门）**：
①smoke1 暴露 V1 判决表未定义分支（z_matched 与 z_plain 同时≥2）→ 补分支标签
READS-THROUGH-RECOVERY+HH-CONFOUND；②smoke1 的 KO 随机臂出现完全相同坍缩值（0.237×3）
→ 增加「巨模神经元能量分解」诊断（top-1/5/16/64 份额），不改变 V2 门本身。
③**布局审计发现**：实测 model.attention 返回 (nn,width,H,hd)，p6z.forward_z（3935 已落盘）
的 z[arange,:,ap,:] 实际读 head=ap 的全部 width 位置——P6z 逐 head 读出捕获存在布局错位
（P6u 的 KO 机器按 dim2 索引、不受影响）。P6af 本地改用正确索引 z[arange,ap,:,:]，
P6z 复审列入 3942 队列。

## 研究问题
P6ad 定案的 ISO0 L4 近秩 1 公共模巨模（cm≈0.9、范数 429/331、与全部类质心 |cos|≈1.0）到底是什么：
它与 P6ae 恢复子网（top-256 正贡献，跨类共享 29×）、HH 高激活神经元、L32 read 五 head {13,4,8,26,5}
是什么关系？上下文坍缩是否可由恢复子网因果 KO 复现（队列①②合并；队列③ BOOST、④ PLACE 特异性顺延 3942）。

## 臂与测量（全部跑前固定）
- **V1 读出对齐（W_down 列谱）**：巨模方向 m=ISO0 L4 MD 行均值。恢复集=class_contrib[L4] top-256 正贡献
  （P6ae 单前向逐行贡献机器，blocks 4-12，取 L4 条目）。对照：①plain 随机 256 神经元 ×200 组；
  ②**HH 匹配随机**（按 ISO0 L4 平均 HH 激活十分位分箱，箱内随机采样 ×3 组，幅度匹配对照=P5b 教训）。
  指标：mean|cos(m, W_down[:,j])|。门：z_matched≥2 且 z_plain<2 → READS-THROUGH-RECOVERY；
  z_matched≥2 且 z_plain≥2 → READS-THROUGH-RECOVERY+HH-CONFOUND（对齐部分由激活幅度解释）；
  z_matched<2 且 z_plain≥2 → HH-CONFOUND；否则 NO-ALIGNMENT。
- **V2-附（诊断，不进判决）巨模神经元能量分解**：C_j=HH̄_j·(m·W_down[:,j])（一阶分解，
  MD_i≈Σ_j HH_ij·W_down[:,j]），报告 C² 份额 top-1/5/16/64 及其与恢复集的交集。
- **V2 坍缩因果 KO（ISO0 前向，L4 span 全位）**：臂=nat / pos（L4 恢复集）/ neg（bottom-256）/
  rand×3 / HHmatched×3。指标：MD 行均范数比 ratio=‖MD_ko‖/‖MD_nat‖、cm、方向 cos(m_ko,m_nat)。
  门：pos ratio≤0.5 且全部 rand≥0.8 → CARRIER-CONCENTRATED；pos<min(rand)−0.1 但不过上门 →
  PARTIAL-CARRIER；否则 NOT-CARRIER（巨模与恢复子网独立）。
- **V3 HH 身份**：ISO0 L4 平均 HH top-256 集与恢复集 Jaccard，vs 随机对基线（20 对）。
  门：J/J0≥3 → SAME-SET；≤1.5 → DISTINCT-SETS；否则 PARTIAL-OVERLAP。
- **V4 五 head 关系**：FULL 64 行前向至 L32，答案位逐 head z→o_proj 映射（p6z.forward_z 机器）。
  指标：|cos(head 读出方向行均值, m)|。五 head 集的均值 vs 200 组随机 5-head 集 → z 分数。
  门：z≥2.0 → READ-ALIGNED；否则 READ-ORTHOGONAL。附全 32 head 剖面（探索性，不进判决）。
  注记：五 head 定义于 WHO 材料（P6s/P6u），本次为跨材料迁移检验，如实记录。

## 判决组合
四判据独立记录；总标签：V2=CARRIER-CONCENTRATED 且 V1=READS-THROUGH-RECOVERY →
MEGAMODE=RECOVERY-SUBNET-CARRIER；V2=NOT-CARRIER 且 V1=NO-ALIGNMENT →
MEGAMODE-INDEPENDENT（巨模另寻载体）；其余按组合如实并述。

## 纪律条款
- 捕获门：AM 状态 std>0+范数>5；MD delta std>0+范数>0（delta 量级合法亚状态尺度）。
- KO 索引=span 位置×神经元广播（forward_cap ko_map 机器，已验证）。
- 材料先滤 ptype 再切片（true_material 已处理）；smoke 只验管道（K=64、随机组 50）。
- forward_blocks 半开区间；float64 贡献计算；np.float64→JSON 转 float。
- freeze 后任何改动重走 selftest+freeze+smoke（序号递增）。
