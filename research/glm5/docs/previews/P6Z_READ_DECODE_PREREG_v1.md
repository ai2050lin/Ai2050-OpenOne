# P6Z_READ_DECODE_PREREG_v1

Phase 3935 — P6z read 五 head 输出解码：read 在读什么（主体/动作/地点三分辨）。

## 背景
- P6s（3928）：L32 read=少数 head 特化（top5={13,4,8,26,5}，PR 6.4，STD/BLANK 同集），L36 另一组分布式（top5={28,30,18,19,24}，Jaccard 0.17）；INV read 消失谱恰为该组。
- P6u（3930）：五 head KO 全臂 drop=0（因果惰性于答案路径）；dlogit 5HEAD=0.222≫RAND（有内容但非答案路径）。
- 未决：read 载体**读的是什么内容**——主体（答案身份）、动作、还是地点（事实语境）？

## 设计（P6k 材料 320 行=64 facts×5 臂 WHO 口径，复用）
- **read 向量**：答案位（prompt 末 token）在 L32 的 per-head attention 输出 z_h（heads×128），经 o_proj 列切片映射回 4096：v_h=W_o[:, h·128:(h+1)·128]@z_h；五 head 拼接=read 表征。对照集：L36 top5、随机 5 head（seed=39351）、全 32 head。L36 同法捕获。
- **目标**：三分辨 held-out nearest-centroid 余弦解码——subject（4 类=答案）、action（4 类）、place（4 类）；fact 奇偶两折（32/32）取均值；置换 p=1000 次。
- **臂间结构锁定检验**：STD/BLANK（read 在）vs INV/BOX/SOMEONE（read 消失/占位替代）各臂分别解码。
- **判决**：
  - V1 **CONTENT-TARGET:<family>**：STD 臂某目标 5HEAD 解码 ≥RAND5+0.15 且 perm p<0.05，family=argmax{subj,act,place}；否则 **NO-DECODABLE-CONTENT**。
  - V2 **STRUCT-LOCKED**：STD 最佳目标 5HEAD acc ≥ INV +0.15（解码随 read 结构消失而消失）；差 <0.15 → **STRUCT-UNLOCKED**（内容在 head 之外仍可读）。
  - L36/全 head 对照与 BOX/SOMEONE 臂作描述（不进判决）。
- 预测：若 read=「谁」内容载体 → subj 胜出且 STRUCT-LOCKED；若 read=事实语境 → act/place 胜出。

## 纪律
- 全局固定 pad（P6h 口径）；cond/action/subject span 沿用 p6k spans_for_row（offset mapping，cond 用 overlap 口径）；z 于 o_proj 前捕获（未合并布局）；W_o 每 block 加载时快照；解码门 0.15、p<0.05、seed 39351 跑前固定；捕获自检 std>0+范数>5；GPU 后台+stdout 落 .txt。
