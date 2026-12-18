# P4404 PREREG v1.1 — rand 臂读出非线性剂量域检验（F-NLIN 二审）

> v1.1（2026-12-17 00:51）：指标分母口径明确化勘误——r21/r42 分母统一为**外推预测幅**
> |Δ_lo/g_lo|（v1 文字未指明分母，勘察脚本即此口径，标定值全部来自该口径，判定不变）；
> nl_hi 明确为**逐元素 mask**（|Δ(1)_c|>1 逐 (行,类) 元素，选中元素拍平单一 median），
> 非 any-class 选行。两处均为标定-脚本一致性修正，非标定值变更。
>
> v1.2（2026-12-17 00:52）：双峰关联口径勘误——spearman 输入 nl 先 round4 再排秩
> （与勘察标定一致；舍入改变并列结构使 rho 微移 −0.2585→−0.2604）。A4 锚 v1.2 后全过。

冻结时间：2026-12-17 00:50 ｜ GPU：小（rand γ∈{1,2,4} 阶梯采集 双模型 ~30s） ｜ 目标相位：P4404

## 背景与动机

- P4378 F-NLIN（句级线性可分口径）败：sent_gap 0.147、dir_spearman −0.045——但该口径测的是「线性预测器可分性」，非读出函数本身的非线性度。
- P4398/P4403 建立 logits 域分解工具（Δlogit 直接测量），本相位将其推广到 rand 臂：**线性读出假设下 Δ(γ) ∝ γ**，倍增一致性直接测读出非线性。
- P4372 双峰残差（qwen 逐方向 coord 效度 0→0.99）三候选：全维基线位形（F-BASE 弱证据）/token 级读出非线性（本检验）/方向×句交互。本相位裁决第二候选。

## 装置（逐字复用 P4370）

- 方向：`rng = default_rng(43700 + si*100 + k)`，Q=orthonormal_rows(rng.standard_normal((3,H)))，u=Q[0]/‖Q[0]‖
- 注入：Hp = Hr + γ·D0MED·u，γ∈{1,2,4}；Hr/P42 base/states 口径同 P4370
- D0MED_REF：qwen 733.93 / gemma 12283.86
- valid = argmax(base) == ks
- tok_ids = P14.CLS_TOKEN1[model][w] for w in P19.CLS_WORDS

## 指标定义

- Δ_c(γ) = lg_c(γ) − base_c（valid 行）
- **nl_lo**：r21 = |Δ(2)/2 − Δ(1)| / (|Δ(1)|+1e-9)（分母=外推预测幅 |Δ(1)/1|）；
  r42 = |Δ(4)/4 − Δ(2)/2| / (|Δ(2)/2|+1e-9)（分母=外推预测幅）；逐方向 nl =
  3 类×2 对的 median 均值（6 值 mean）
- **nl_hi**：逐元素 mask |Δ(1)_c| > 1（跨 (行,类) 元素，方向内选中元素数 ≥10），
  选中元素拍平取 |Δ(4)/4 − Δ(1)|/(|Δ(1)|+1e-9) 的单一 median
- 双峰关联：spearman(per-dir nl, P4378 per_dir acc78)

## 门（标定来自 2026-12-17 00:46-00:49 勘察，双模型 32 方向全表）

| 门 | 定义 | 冻结判据 | 标定值 |
|---|---|---|---|
| G-NLIN-EXISTS | 双模型 nl_hi med ≥ 0.10 | 均过 | qwen **0.2944** / gemma **0.1475** |
| G-NLIN-MODESPEC | qwen nl med / gemma nl med ≥ 2 | 过 | 0.4760/0.1029 = **4.63** |
| G-BIMOD-LINK | \|spearman(nl, acc78)\| ≥ 0.35 任一模型 | 预期败 | qwen **−0.1472** / gemma **−0.2604**（p=0.42/0.15） |
| G-BIMOD-LEVEL | 双峰行 vs 中间行 nl 中位差 ≥ 0.10（qwen） | 预期败 | 0.4314 vs 0.5177（差 −0.086，反向） |

## 判决表

- 三门 NLIN/MODESPEC 过 + LINK 败 → **NLIN_MODESPEC_NOT_BIMOD_DRIVER**（F-NLIN 候选二败，剂量域口径强于 P4378 句级）
- LINK 任一模型过 → **NLIN_DRIVES_BIMOD**（F-NLIN 确立）
- NLIN 门败 → **NLIN_DOSELINEAR**（读出剂量线性，F-NLIN 关闭且 P4378 败因=口径）

## 锚

- A1 装置锚：γ=8 臂重算与 P4370 raw `r{k}_logits` 逐位 dev max == 0（双模型）
- A2 qwen nl_hi med == 0.2944（round4 容差 1e-4）
- A3 gemma nl_hi med == 0.1475（round4 容差 1e-4）
- A4 spearman qwen == −0.1472 / gemma == −0.2604（round4 容差 1e-4）

## 方法学守卫

- nl_hi 大信号子集先行（|Δ(1)|>1）防小信号分母爆炸伪非线性；qwen amp med 1.079 / gemma 2.325 logit 确认信号量级
- 双峰行定义 (acc78<0.25)|(acc78>0.75) 同 P4378 per_dir
- γ=8 塌缩区不入 nl 指标（仅作装置锚）
- 同义反复守卫：G-BIMOD-LINK 用 acc78（P4378 冻结产物）而非本轮重算量，避免循环
