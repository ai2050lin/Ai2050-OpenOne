# P6Z_RECHECK_PREREG_v1（Phase 3943）

日期：2026-12-11 05:05 ｜ 模型：GLM4-9B ｜ 材料：p6k.build_rows（320 行，64 facts × 5 arms STD/BLANK/INV/BOX/SOMEONE，与 3935 完全一致）
脚本：tests/gpt5/p6z_recheck.py ｜ 结果：tests/gpt5/result/p6z_recheck/
预留：phase_allocations.jsonl pid 19836 @ 2026-12-11 05:02:34

## 背景（非数据驱动，来自 3941 审计）

P6af（3941）探针证实两件机器级事实：
1. attention z 布局 = **(nn, width, H, hd)**（位置 dim1、头 dim2）；
2. 左填充下答案位 = **width-1**。

p6z.forward_z（3935 已落盘）双重错位：
- `ap = width - len - 1` 落 pad 区（左填充下 pad 位于 0..width-len-1）；
- `z[arange, :, ap, :]` 实际取「head=ap 的全部位置」(nn, width, hd)，随后 read_vecs 按 `zz[:, h, :]` 当作「每 head」切片——即读的是「位置 h」而非「head h」。

3935 判决（NO-DECODABLE-CONTENT / STRUCT-UNLOCKED；STD h32 与 rand5 逐位相同 0.25/0.25/0.5）存疑。

## 预注册设计

一次前向同取双捕获（同一 z 张量两次索引，前向成本不变）：

- **BROKEN 臂**：逐字复现 3935 索引（ap=width-len-1, z[arange,:,ap,:]）——验证能否复现 3935 数字，坐实错位解释。
- **FIXED 臂**：ap=width-1、zb=z[arange, ap, :, :] → (nn, 32, hd)。

协议不变量：p6z.read_vecs / nc_decode（v2 train-only centering）/ folds_strat / MARGIN=0.15 / N_PERM=1000 / SEED=39351 / rand5={3,26,31,13,17} / headsets {h32=(13,4,8,26,5), h36=(28,30,18,19,24), rand5, all32} 全部原样复用。

## 判决门（跑前固定）

- **R1（内容性，FIXED）**：STD h32 best-target acc − rand5 best acc ≥ 0.15 且 p<0.05 → `CONTENT-TARGET:{best}`；否则 `NO-DECODABLE-CONTENT`。
- **R2（结构锁定，FIXED）**：h32 STD best − INV best ≥ 0.15 → `STRUCT-LOCKED`；否则 `STRUCT-UNLOCKED`。
- **R3（翻案判定）**：
  - BROKEN 复现 3935（STD/INV 两臂 h32 与 rand5 关键 cell 与原 report 一致 ±0.02）且 FIXED R1/R2 ≠ 3935 判决 → **OVERTURNED**（3935 判决=捕获错位伪影，MEMO 修订）；
  - BROKEN 复现且 FIXED 判决与 3935 相同 → **VERDICT-ROBUST**（原判决非错位伪影）；
  - BROKEN 不复现 → **CAPTURE-IRREPRODUCIBLE**（中止解释性结论，另查环境差）。
- **R4（剖面）**：FIXED 逐 head acc 剖面（32 head × 3 targets，STD 臂），检验「place 0.5 全 head 一致」是否为错位伪影。

## 预期与替代解释

预期 OVERTURNED（BLANK 臂三 headset 数字逐位相同已是「读同一批东西」的指纹）。替代解释：若 FIXED 仍无内容（各 target acc≈chance 0.25/0.5），则 3935 结论在正确捕获下依然成立——五 head 读出确实不含 decodable 内容，此时须重新解释 3935 数字为何 headset 不变（可能来自共享的低维结构成分）。

冻结：freeze1 后仅允许修崩溃类 bug（改动重走 selftest→freeze N+1→smoke→main）。
