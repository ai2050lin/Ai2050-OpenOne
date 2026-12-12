# P5b Prereg (Phase 3901): suppression head ablation redesign —
# amplitude-matched random control and K dose pairs at K=6/16/32.

## 背景
P5z（3886）ZERO-K6 lift≈0 → SUPPRESSION-DIFFUSE；P5ai（3897）扩 K 至
16/32 ZERO 仍全≈0，但 mean-replacement 随机对照自身 +0.085 触发
MACHINERY-FAIL——**mean 替换有非特异钝化（头部自然输出近零→置零
no-op，均值替换=大幅扰动注入），ZERO≈0 的「无效应」解释不唯一**。
本轮用幅度匹配对照把 K 消融转正：把「头输出内容」与「输出幅度」解耦。

## 设计（P5z 机器逐位复用：材料 gen_material_v2、per-head 排名、
P5O.asked_ratio 口径、答案 flip；blocks {2,4,6,8}）
E1：per-head pooled asked-ratio 排名（同 P5z，NAT 捕获一次）。
E2 三臂 × K∈{6,16,32} 共 9 臂：
- ZERO-K：排名前 K 低 ratio 头输出置零（P5z 协议）。
- AMPRAND-K：同 K 头输出替换为**逐行幅度匹配随机向量**（每样本每头：
  z_slice 范数保留，方向随机高斯）——内容破坏、能量不变。
- RAND-K：K 个随机头置零（机器对照，P5z ctrl 口径）。
读出：L4 asked-ratio lift（对 NAT）、L8 lift、答案 flip 变化。
RNG 种子 39011；n：main 全材料（P5z 口径 ~198），smoke 12 行。

## 门（冻结）
- G0 复现：NAT L4 ratio < 0.5（P5o 锚 0.019 量级），违反 →
  REPLICATION-DRIFT。
- G1 机器：RAND-K6 lift < 0.10，违反 → MACHINERY-FAIL。
- G2 承载：任一 ZERO-K lift ≥ 0.10 → HEADS-PARTIAL（更大 K 下
  头级载体显现，报告首个 K）。
- G3 内容敏感：G2 不过且任一 AMPRAND-K lift ≥ 0.10 →
  CONTENT-SENSITIVE（置零被吸收但内容破坏不被吸收——头输出内容
  有承载作用而幅度无）。
- G4：全臂 < 0.10 → DIFFUSE-CONTENT-CONFIRMED（内容级分布化上界
  推至全体头数、含内容破坏口径；ZERO≈0 不能归因于 no-op——
  AMPRAND 同能量扰动亦无效应）。

## 判决树顺序
G0 → G1 → G2 → G3 → G4。附注：lift 的统计显著性无逐行配对检验
（P5z 同口径，比值中位数之差），门 0.10 沿用 P5z/P5ai 校准。

## 硬伤预案
单 seed；AMPRAND 高斯方向与自然输出流形不匹配（扰动可能超出自然
变化范围——若 G3 触发需再设计流形内对照）；blocks 限定 {2,4,6,8}，
结论不外推到深层。
