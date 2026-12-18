# P4371 PREREG v1 — 剂量匹配的协同/正交分解（2026-12-16 22:32 冻结）

## 1. 动机（含对 P4369 跨相位结论的预分析勘误风险）

预分析（零 GPU，P4340/P4369 冻结 raw 复核）发现：

1. P4340 `flip_stats` 函数名误导，实际返回 own 率（argmax==kd）；
   gate['c1']=0.2176 即 src_dm_c1 的 own 率（raw 逐句 fv 复算一致）。
2. P4340 全部臂均为**子空间限制**注入（src_dm→U_src、f3_dm→U_f3、
   rand_dm→Q），不存在「完整 D 重放」臂。
3. P4369 full 臂剂量标度为 c·λ²·proj（继承 P4346 自身放大臂），
   P4340 src_dm 剂量标度为 c·λ·proj——两者**每句剂量不同**。
   qwen 上 P4340 src_dm_c4（λ 剂量 4×）own=0.7355 与 P4369 full_c1
   （λ² 剂量）own=0.7357 精确吻合 → P4369 MEMO 中「Δ=0.52 归因于
   U_src 外正交分量干涉」的跨相位比较**被剂量标度混淆**，该归因
   未被任何同剂量对照支持。
4. P4369 **内部**（同 λ² 标度）的三轴 vs 单轴比较（qwen 0.736>0.477）
   不受上述混淆影响，但需在 λ 剂量口径下复验协同是否稳健。

## 2. 假设

- H_SYN：三轴同时注入（U_src 限制）优于最强单轴，且在剂量匹配
  （λ 标度）下成立 → 类对轴间协同真实。
- H_ORTH：完整 D（含 U_src 外正交分量）与 U_src 限制重放在同剂量
  下 own_kd 无差（|Δ|<0.05）→ 正交分量中性；若 full_dm−fullD≥0.10
  → 正交干涉成立（P4145/P4157 呼应线）；若反向 ≥0.10 → 正交增益。
- H_SIGN（gemma 弱分歧）：gemma 单轴 c1 臂 favor ks（own_ks 高），
  负号臂应 favor kd 若为纯符号翻转结构；否则为轴特异响应。

## 3. 臂（每模型，si=1..4，剂量 c∈{1,4}，冻结口径=P4369/P4340 同构）

材料：P4338 states（Hr/Hd 逐步）、P4342 base（valid）、P4340 raw
（ks/kd）。λ_i = d0_i/ds_i（逐行，step0 U_src 投影范数比）；proj = D@U_src.T；
v_all = λ[:,None]*proj。

| 臂 | 注入 | 来源 |
| --- | --- | --- |
| ax{j}_c{c} | Hr + ((c·λ)[:,None]·v_all[:,j]) @ U_src | P4369 锚（am 位级） |
| full_c{c} | Hr + ((c·λ)[:,None]·v_all) @ U_src | P4369 锚（am 位级） |
| srcdm_c{c} | Hr + ((c·λ)[:,None]·proj) @ U_src | P4340 锚（own 率池化 dev<0.02） |
| sgl{j}_c1 | Hr + ((λ)[:,None]·proj[:,j]) @ U_src[[j]] | 新：λ 剂量单轴 |
| fullD_c{c} | Hr + (c·λ)[:,None]·D | 新：全空间 λ 剂量 |
| neg{j}_c1 | Hr − ((λ)[:,None]·proj[:,j]) @ U_src[[j]] | 新：符号探针 |

## 4. 门（池化 steps 1..4，spec_counts 口径=P4369）

- G_ANCH46：P4369 ax/full 臂 am 最大不一致 < 0.02。
- G_ANCH40：P4340 srcdm 臂 own 率池化 dev < 0.02。
- G_SYN_DM：pooled full_dm_c1（=srcdm_c1 同臂）own_kd − max_j sgl{j}_c1
  own_kd ≥ 0.10 → 剂量匹配协同。
- G_ORTH：Δ_ORTH = srcdm_c1 own_kd − fullD_c1 own_kd；
  |Δ|<0.05 → ORTH_NEUTRAL；srcdm−fullD ≥ 0.10 → ORTH_INTERFERE；
  fullD−srcdm ≥ 0.10 → ORTH_GAIN。

## 5. 判决映射

- ANCHOR_FAIL：任一锚失败（中止，不解释）。
- ORTH_INTERFERE_BOTH / _{model}：G_ORTH 干涉且量级 ≥0.10。
- SYN_DOSE_MATCHED_BOTH：G_SYN_DM 双模型过且 ORTH_NEUTRAL。
- SYN_ORTH_MIXED：协同过但正交非中性。
- NO_SYN_{...}：协同门败。
- 附记：符号结构表（每轴 own_kd(sgl) vs own_kd(neg)）不设门，登记。

## 6. 盲与纪律

- 新臂（sgl/fullD/neg）判据先冻结本文件后跑；sha256 记录于 report。
- report 必须含逐步全表（REPORT_STANDARD_v1 §2）。
- MEMO 中同时登记：P4369 跨相位 Δ=0.52 归因勘误（以本相位同剂量
  对照为准）。
