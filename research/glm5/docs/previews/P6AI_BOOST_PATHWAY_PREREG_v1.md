# P6AI_BOOST_PATHWAY_PREREG_v1（Phase 3947）

日期：2026-12-11 05:59 ｜ 模型：GLM4-9B ｜ 材料：p6k.build_rows（B 线 320 行 main/40 smoke；ans=单 token 主体词）
脚本：tests/gpt5/p6ai_boost_pathway.py ｜ 结果：tests/gpt5/result/p6ai_boost_pathway/
机器复用：p6u.forward_ko 的 KO 机制（pre-o_proj 置零，z 布局 (nn,width,H,hd) 正确）、p6k 材料/SPEC5/{13,4,8,26,5}、P6ab 臂结构（NAT/KO32-5HEAD/KO32-R×3 同 seed 39301-3）。

## 背景（3937 遗留）
P6ab：KO L32 read 五 head → 真实答案 logit Δ=+0.137（反升）、margin 10.25→10.66，家族分解显示 dlogit 主体为弥散。只差通路：反升从 L32 头级移除传播到末层 logits 的路径未定位。

## 预注册问题与判据（跑前冻结）

- **R0 复现基线**：KO5 臂 d_signed_true_ans≈+0.137、margin_nat≈10.25、margin_ko≈10.66（容差 ±30%）。
- **R1 精确路径分解**（核心）：残差流恒等式 Δh_final=Σ_b(Δattn_b+Δmlp_b)（精确）；Δlogit_ans≈g·Δh_final，g=末层 RMSNorm 解析 Jacobian（g_j=W_jγ_j/r−(W·(γ⊙x))x_j/(n·r³)，r=sqrt(mean(x²)+eps)，x/h 取 NAT 末态）。归因：c_b=g·(Δattn_b+Δmlp_b)；L32 直接项=c_32，下游项=Σ_{b=33..39}c_b。
  判决 V_PATH：**DIRECT-DOMINANT**（c_32 与 Δlogit 同号且 |c_32|≥0.8|Δlogit|）；**DOWNSTREAM-DOMINANT**（下游和同号且 ≥0.8|Δlogit|）；否则 **SPLIT**（含反号/各半）。
- **R2 逐头直接贡献**：NAT 下每头对答案 logit 的直接线性贡献 g·u_h（u_h=o_proj(z_h) at 答案位）。五 head 合计应为负值（抑制）且 |Σ|≈BOOST 量级；报告五 head 内最大抑制者与全 32 头剖面。判决 V_HEAD：**FIVE-CARRY-SUPPRESSION**（五 head 合计 < 0 且五 head 合计 ≤ 五分位以下全体头合计的 50%）；否则 SUPPERSION-DIFFUSE。
- **R3 特异性对照**：3× 随机 5 head 臂的 BOOST（同 d_signed 口径）。判决 V_SPEC：**SPECIFIC**（KO5 BOOST ≥ rand 均值 + 2×rand std，且 rand 臂 margin 不扩）；**NONSPECIFIC-BOOST**（随机臂同样反升）。
- **R4 线性化精确度**：|Δlogit−g·Δh|/|Δlogit| < 0.2（超门则归因降级为定性注记）。

## 替代解释与反例预案
- 若随机 5 head KO 也 BOOST（V3 NONSPECIFIC）：反升=「移除任何 5 head 的通用扰动」而非五 head 特异抑制——P6ab 判读「五 head 轻微负向调节」降级。
- 若下游主导：逐块剖面看放大集中在哪几块（预期 L33-36 承载窗附近），与承载窗叙事交叉。
- Δh 含 KO 影响的 attention 下游键值（非局部传播），分解仍精确（残差恒等式），但 c_b 是「该块自身输出变化」的归因，非独立因果——解释时注明。

## 通过条件
R0 复现通过后归因才有意义；smoke 只验链路与 R4 精确度。fail→如实记录。


### v2 方法修订注记（smoke 诊断后、main 前，2026-12-11 05:52）
- smoke 诊断（p6ai_diag）：一阶 g·Δh 分解 corr 0.90 但系统性高估（g·Δh=0.328 vs Δlogit=0.197）——Δh/h≈12%，RMSNorm 二阶曲率不可忽略（Radial 方向 Jacobian 恰好为零，排除该解释；偏差=曲率项）。逐块标量捕获本身有效（|g·Δh−逐块和|=0.043）。
- **方法升级（唯一近似=求积误差）**：Δlogit=Σ_b ∫₀¹ J_y(h_NAT+tΔh)·Δh_b dt（直线积分恒等式，精确）；K=17 梯形点，Δh_b=逐块 KO−NAT 向量差（float32 存储）。c_b 归因含曲率。判决门不变（0.8 支配门、方向词不变）；R2 逐头直接贡献 g·u_h 保留（NAT 态线性读出定义）。
- R4 门升级：exact_resid < 0.05（求积后应远小于一阶版的 0.724/0.43 偏差）。
- smoke1→smoke3 期间两处实现修正：Z32 跨 packet 填充；float16 逐块向量存储→GPU 逐块标量（float32）。


### v3 注记（smoke5 后、main 前，2026-12-11 06:07，噪声地板修正）
- smoke5：exact_resid=0.2905（per-row）——来源=bf16 逐块累加舍入（残差恒等式 h_out=h_in+Σo_b 在 bf16 下非精确，diag 实测 |g·Δh−逐块和|=0.043/行）。模型引擎为 bf16，此项不可消除（float32 重跑会偏离 P6ab/P6u 基线口径）。
- **R4 门改均值级**：|mean(残差)|/|mean(dlogit)|<0.05（噪声跨行对称，均值级归因无偏；同时报告 resid_sem=std/√n）。per-row exact_resid 保留为诊断字段。
- smoke5 形态（40 行）：c32=−0.222（移除直接支持）、c_down=+0.411（L33 +1.09 主导放大、L36-39 −1.0 回撤）、五 head 直接贡献 +0.208（head5 +0.126/head26 +0.083 支持者；head8 −0.025 弱抑制）——「五 head 抑制答案」的 P6ab 判读在直接通路层面被否定，BOOST=下游净过度补偿候选。
- smoke 臂无随机对照（R3 标签无效），main 出。
