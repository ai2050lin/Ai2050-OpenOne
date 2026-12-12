# P3l 预注册：中层骨架因果 patch（L20 色子空间替换→行为读出）v1

## 0. 冻结信息
- Phase: 3854；类别 E2（干预=线索）；GPU GLM-9B（kv_bf_glm9 引擎，单模型）
- 材料: P3i v2 prompts 的 color-ask 臂（66 行）+ 反事实源 prompts（198 行）
- 动机: P3852 证明中层构型跨 ask 保守（SKELETON-ASK-ROBUST）、P3850 预言
  骨架坐标存储内容但低维干预推不动行为（margin-acc 反相关，P3f）。本轮
  直接检验：**中层（L20）色子空间坐标是否行为承载**。

## 1. 干预设计（冻结）
- **Pass A（基线）**：66 个原始 color-ask prompts 全层前向，收 L20 末位状态
  h_orig(i) 与最终 logits（baseline）。
- **色子空间**：h_orig 按 11 色质心→臂内中心化→SVD 取前 10 右奇异向量
  V_color（4096×10，列正交）。
- **Pass B（源）**：198 个反事实源 prompts（同 item、同问法、grounding 颜色词
  替换为 k′；k′ 取真色 k 的 +1/+4/+7 mod 11 轮转，保证 k′≠k 且覆盖多样性），
  收 L20 末位状态 h_src(i,k′)。
- **Pass C（patch）**：对每对 (i,k′)，以原始 prompt 走块 0..20，末位状态
  h ← h_orig(i) + α·V V^T (h_src(i,k′) − h_orig(i))，继续块 21..39 → logits。
  α ∈ {0.5, 1.0, 2.0}（剂量响应；α=1 主判）。
- **Controls（D6，全部 198 对）**：
  ①随机子空间：V_rand = 4096 维 Haar 随机 10 维正交基，同公式同 α=1；
  ②错配 patch：h_src 按 item 错位（permute item 对应、保持 k′ 槽位）；
  ③幅度匹配高斯：V V^T ε，ε~N(0,1)，逐行缩放至与真实 patch 幅度一致。

## 2. 读出与主判（冻结）
- 11 色 token（' black' 等，已验证整词单 token）末位 logit 为 score(k)。
- **M1（主判）**：Δflip(i,k′) = [score(k′) − score(k)]_patch −
  [score(k′) − score(k)]_baseline(i)。报告 α=1 色子空间 patch 的 Δflip 中位数
  vs ①随机子空间 Δflip 中位数（同 198 对）。
- **门（形状+倍数）**：
  ①剂量响应：med(Δflip) 在 α=0.5→1→2 单调不减且 α=2/α=0.5 ≥ 1.5；
  ②adj = (med_patch − med_ctrl①) / sd_ctrl① ≥ 3 且 gain = med_patch −
  med_ctrl① ≥ 0.5（logit 差单位）；
  ③翻转率（argmax_{11色} 从 k 变为 k′）patch 高于三 controls 的最大值。
- **判决**：
  - 三门全过 → **CAUSAL-CARRY**（E2）：中层色子空间坐标行为承载。
  - ①②过、③不过 → **LOGIT-CARRY-ONLY**：承载止于统计读出（margin）。
  - 否则 → **INSULATED**（E2）：骨架坐标存储但行为绝缘——「几何≠计算」
    第十次，与 P3f margin-acc 反相关互证。

## 3. 已知陷阱与预防
- patch 后续块需要全序列 KV——Pass C 必须重跑块 0..20（不能只带末位状态）。
- baseline argmax 可能不是真色 k（如实报告 baseline accuracy，不删样本）。
- 色子空间来自原始 run 的 h_orig 质心（冻结来源，不用源 run）。
- fp32 状态、logits fp16 落盘；每 packet 打进度日志（AGENTS 第 9 条）。
- selftest（CPU）：①V V^T 幂等与替换公式；②Δflip 机器（合成 logits）；
  ③剂量单调判定；④controls 生成器（正交性/错位对应）；⑤k′ 轮转无自反。
- smoke：3 items × 1 k′ 全 controls 管线；磁盘与显存按 AGENTS 第 11/13 条。

## 4. 失败动作
- INSULATED → 下轮把 patch 窗移到塌缩带后沿（L24/L30）与发射层前（L36-38），
  定位承载窗；并结合 P3k 主平面身份。
- CAUSAL-CARRY → 下一阶段做跨属性（size/texture）与跨域复验，进入齿轮复用表。
