# PREREG — COLOUR_P5AD_GLM9_STEPANATOMY_v1 (Phase 3890)

## 目标命题（E2，可证伪）
P5ac 在检索域（P5q 臂 A 材料 two-object colour，seed=38681）测得
flip L31 0.395 -> L32 0.845（跳 0.45，ONSET-STEP）。本 phase 在样本级
解剖这次跳变：对每一样本分别在 L31、L32 记录逐样本 flip（0/1），
构建 2x2 转移矩阵，分辨两种开启模式：
- H-SYNC：同一批样本在两窗同步翻转（共享机制整体越门）。
  预测：逐样本一致性 agree = mean(f31==f32) 高，n01≈n10 小。
- H-SUBSET：L31 已翻子集在 L32 保持翻转、新子集加入（子集扩张）。
  预测：n10≈0（先翻者不撤），n01 贡献跳变主体，agree 低。

## 材料 / 模型 / 协议
- 模型：GLM4-9B（kv_bf_glm9.Engine，本机 GPU），协议逐位沿 P5ac：
  gen_twoobj(n=200, seed=38681)，P5F.forward_src_last(w) 逐窗源捕获，
  colour_space 位移投影，run_patch_at(alpha=1.0, b_last=w)。
- 窗：L31、L32 两窗；逐样本 flip 向量保存。
- 附带：逐窗 lens margin / top1（P5ac 口径）。

## 冻结统计量
f31 = mean flip(L31)；f32 = mean flip(L32)；
agree = mean(f31 == f32)；n01 = #{f31=0, f32=1}；n10 = #{f31=1, f32=0}。

## 门（冻结，v2 — launch 前修订）
- G1 复现：floor acc >= 0.8；|f32 - 0.845| <= 0.15；
  |f31 - 0.395| <= 0.15（L31 锚取自 P5ac main）。
  违反 -> REPLICATION-DRIFT。
- G2 搅动：n10 > 0.30 * max(n11, 1) -> STEP-CHURN
  （L31 翻转子集大量回撤 -> L31 flip 含假阳性成分，真实开启窗更陡）。
- G3 子集扩张：否则 -> STEP-SUBSET-EXPANSION
  （回撤率低 -> L31 已翻子集稳定保持，L32 新子集加入，开启按样本
  异质推进）。
判据顺序：G1 -> G2 -> G3。

### v2 修订注记（launch 前，非数据驱动）
v1 的 H-SYNC 判决（agree >= 0.80）与 G1 锚门联合不可满足：跳变
f32 - f31 = 0.45 强制 n01 - n10 = 90，agree 数学上限
(200-90)/200 = 0.55 < 0.80。且 STEP-MIXED 分支不可达
（n01 >= (f32-f31)*N 恒成立，n11 <= f31*N）。原三判决结构在
selftest 中暴露，launch 前替换为回撤率二分（CHURN / SUBSET），
与锚门相容。本次修订不涉及任何真实数据。

## 已知硬伤（预注册）
- L31 锚 0.395 与 L32 锚窗在 P5ac 同一次 main 内测得，属同材料
  复用而非独立材料；单 seed。
- flip 是 argmax 二值量，margin 接近 0 的样本在窗间可能因数值噪声
  摆动 -> n10 > 0 可能含噪声成分，G4 仅在 n10 主导时触发。
- 源捕获窗 = patch 窗（逐窗源捕获约定，与 P5ac/P5q 一致）。

## 失败动作
任何门失败 -> 判决不进账本，转机器审计；材料崩 -> 换 seed 重采需新预注册。
