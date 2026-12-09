# COLOUR_C19_GLM9_SUBBAND_PREREG_v1

**Phase 3817 · C15/C18 家族第 3 轮（D12 预算满额，本轮后本子空间止损） · 日期 2026-12-08**

## 1. 背景与问题
C18（P3816）判 CHAIN2-RESOLVED-MIXED-WINDOWS（E2 线索 E+1）：两跳链 chain2=0.5625，share_T=0.4844（blockT 0.0781 近全灭），share_R2=0.0078（rel2 keys 零效应），三窗 share early/mid/late=0.4219/0.4297/0.3672（Σ≈1.22，无单窗主导，与 C13 GLM-14B 六带扫描可加性破坏模式同型）。
C19 问：**三窗均匀是「每窗独立承重」还是「更细亚带内存在主导核」？**

## 2. 假设（主判+备择，D6）
- **H-NARROW（主假设）**：三窗均匀内有主导半带核 → 满足判决主门后 max 亚带份额≥2×次大且≥0.10 → `CHAIN2-LOC-<BAND>`（E2 线索 E+1）。
- **H-ROBUST-MIXED（备择一）**：六半带仍均匀（无半带达 2× 次大）→ `CHAIN2-MIXED-CONFIRMED`（D16：可加性破坏跨尺度稳健，读取分布式结构入账）。
- 备择二：chain2<0.50 且 chain1≥0.50 → `CHAIN2-NULL`（止损，E 负结果记账）。
- 备择三：`NULL-CONTROL-ABSENT` / `LEAK-DETECTED` / `TECH-FAIL`。

## 3. 设计
- **12 臂 × 64 伪词三元组 × 2 帧 = 1536 行**；材料生成器与 seed=2026120818 与 C15/C18 完全一致（三元组与帧逐位一致，跨轮可比），MATERIAL_TAG 区分出处。
- 臂：base（地板 1/11）/ direct2（R-MET-55 硬门 ≥0.60）/ chain1（复现门 ≥0.50，C15 同生成器 GLM 0.8906）/ chain2（主臂，主门 ≥0.50）/ chain2-blockT / chain2-blockR2（全深度锚，复现 C18）/ **六半带臂** chain2-blockT-ear1(L0-6) / ear2(L7-13) / mid1(L14-20) / mid2(L21-27) / lat1(L28-33) / lat2(L34-39)。
- 半带边界=C18 三窗等分（架构先验，不按数据峰微调，R-MET-56 精神）。
- 阻断=span 级 keys（阻断窗=teach 句 span×指定层）；窗口化臂接线门：窗起点前各层投影差恒 0（因果性）+ 窗内最大差>0。
- 三位置投影终点（ask 名词位/末位/rebind 位，各 40×11 全曲线，D25）；rebind 写穿剖面同 C18（无硬门）。

## 4. 判据（形状判据，禁绝对差阈值）
- share_T / share_R2 同 C18；share_<band>=acc(chain2)−acc(对应半带臂)。
- 主判：chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 且 **max 亚带份额 ≥ 2× 次大且 ≥0.10** → CHAIN2-LOC-<BAND>（BAND∈ear1/ear2/mid1/mid2/lat1/lat2）。
- chain2≥0.50 且 (share_T>0.10 或 share_R2>0.10) 但无主导半带 → CHAIN2-MIXED-CONFIRMED（D16）。
- 门序：TECH-FAIL → LEAK-DETECTED（base>0.30）→ NULL-CONTROL-ABSENT（direct2<0.60）→ CHAIN1-LOW（chain1<0.50，禁解读 chain2）→ 主判。
- 全深度锚复现检查（非门）：share_T 与 C18 0.4844 同量级（±0.15 带内报告，出带即报方法异常）。

## 5. 副报（预注册）
- **white 回退分层**（C18 离线再分析升级）：chain2 失败 case 中 winner==white 占比（对照锚 C15 0.7857 / C18 0.8036）；检索成功子集的六半带份额分量（subband_ok_only）。
- rebind 位写穿增益曲线（同 C18 四段带，>0.05 剖面级信号）。
- blockR2 混淆并列（同 C18：同时移除 B 线索与 C 的第二键）。

## 6. 止损与预算
- C15/C18/C19 = 推理链子空间 3 轮满额（D12）：无论判决如何，本轮后不再重开同设计；后续方向=keys/values 分离 patch、zh-conflict 机理、P2 结晶扫描。
- CHAIN2-MIXED-CONFIRMED 也止损亚带路线（读取分布式结构入账）。

## 7. 功效
- n=128/臂：floor 0.091 vs 主门 0.50 power>0.999；share MDE≈0.10（D19/D23）；2× 主导判据 MDE：次大份额 ~0.1 时主导份额检出阈 ~0.24。
- 1536 行 GLM 层流估单段 ≤28 min；CAP=2400s；smoke=rehearsal=全部 12 臂（门全 exercised）。
- GPU 预算实定（R-MTH-40）：C18 9 臂 1152 行实测 gpu 611.3s → 12 臂 1536 行 ≈ 815s，余量 >60%。

## 8. 判决后规则
判决后不调阈值；修订仅追加本文件 §9。E 集记账按 verdict：LOC-<BAND> → E2 线索 E+1；MIXED-CONFIRMED → D16（不占 E）；NULL/门败 → NULL 记账。
