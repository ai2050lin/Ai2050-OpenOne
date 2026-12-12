# COLOUR_C13B_Q4_PAIRBLOCKS_PREREG_v1（成对阻断交互矩阵，冻结版）

日期：2026-12-07 20:4x｜模型：Qwen3-4B BF16 单快照（引擎 kv_bf_qwen4）｜派生：tests/gpt5/unaided_colour_c13b_q4_pairblocks.py（源 C13 六带扫描脚本）

## 1. 动机与命题

C13 MAP-SUPERADD：Σ share=1.163 ≫ flip4=0.713（缺口 0.450=63%）——读取端干预不服从一阶加法。C14 亚带表（B0b 载入主载体、B12b-d prior-ward、P3 SHARED-LATE-READS：B0B5 联合恢复=B0 单独）进一步指向**带间覆盖/冗余结构**。C13b 直接测**成对交互矩阵 r_ij**：15 个两带联合阻断臂逐对检验可加零假设。

可加零假设：flip_pred(i,j) = flip4 − s_i − s_j（s_i 同 run 单带重测）。交互项 Δ_ij = flip(ij) − flip_pred。

- Δ > 0（flip(ij) 高于直加预测）：**COVER 型**（份额被共享通路覆盖，联合阻断重复扣减）
- Δ < 0（联合阻断消除更多）：**REDUNDANT 型**（二阶冗余，两条独立通路部分重叠）

## 2. 臂设计（23 臂 × 80 物 × 2 帧 = 3680 行）

base；near-k4；near-k4-blockB0..B5（单带，同 run 份额）；near-k4-blockB{i}B{j}（15 对 = C(6,2)，阻断层集 = 两带并集）。材料生成器与 C13 同一（SEED 不变，仅 MATERIAL_TAG 区分 case_id）；base 前 40 物 C7 归档逐位锚（R-MET-55/57）。

## 3. 门（R-MTH-39/42 预实跑自查）

- 技术门：roundtrip 3680/3680 逐位；repeat 前向逐位相等；teach 臂 logits 差 >0；6 单带臂层特异（带前 ==0、带内 >0）；15 成对臂层特异（**因果上游** < min(band_i[0],band_j[0]) 逐位 ==0、并集起点起 >0——R-MTH-39 第五例修正：跨带中间层下游传播计入 in）。
- 基线硬门：base keep_prior ≥ 0.60，否则 NULL-BASELINE-ABSENT。
- 投影门可达性：CAP=3600（投影门 <1800s；预计单段 ~550s，预防第六例构造不可达）。

## 4. 主判（预注册，判决后不调阈值）

- **PAIR-ADDITIVE**（E+1）：全部 15 对 |Δ_ij| ≤ 0.10——六带超加为累积伪影，复合律只需一阶份额项。
- **PAIR-INTERACTIVE**（E+1）：≥1 对 |Δ_ij| > 0.10——逐对分型：|Δ|≤0.10→ADD；|flip(ij)−min(flip_i,flip_j)|≤0.05→COVER；Δ<−0.10→REDUNDANT；其余→MIXED。r_ij 矩阵入算子代数 §7。
- NULL-BASELINE-ABSENT / TECH-FAIL 按 E 集规则记账。

## 5. 复制锚（报告非门）

flip4 ≈ 0.7125（C13 归档）；单带 flip(B0)≈0.000、flip(B4)≈0.050、flip(B5)≈0.438；B0B5 对：|flip(05)−flip(B0)|≤0.05（C14 P3 SHARED-LATE-READS 复制）。

## 6. 功效与预算

n=160/臂；份额与 Δ 的 MDE≈0.10（D19/D23 报告）；3680 行 ~0.15s/行 → 单段 ~550s，四段 <40 min，低于 3h 授权线（第 13 条）。smoke=rehearsal=全部 23 臂（门全 exercised）。

## 7. 效度边界

单模型（4B）；r_ij 为 4B 特性不推广跨模型（D10/D22）；带位=均匀常量划分（非数据驱动自适应窗）；Δ 网格分辨率 1/160（0.00625），0.10 门 ≥16 个最小可分辨单元。
