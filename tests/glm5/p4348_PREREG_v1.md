# P4348 PREREG v1 — U_src rank 敏感性（2026-12-16 21:26 冻结）

## 0. 查重

受信中心查询：U_src top-8 子空间的剂量匹配臂（对照已闭环的 top-3
P4340）为本项目首次登记。材料=P4338 states（冻结）；GPU 小
（<3 min/模型），串行直接运行。

## 1. 问题

「通道存活」结论（P4340）限定于 U_src top-3。若生成把类信息移入
U_src 的第 4-8 维，top-3 匹配臂的低 flip 部分来自截断而非真实效能
损失。top-8 匹配臂对照可闭合此截断混杂。

## 2. 材料

P4338 states_{model}_step{si}.npz（Hr/Hd）；U8=步 0 D（156 行合并）
SVD top-8 右奇异向量；P4342 base npz（valid/复现锚）；P4340 raw+gate
（top-3 对照值）。行序=P4319 F1 断言。

## 3. 设计

与 P4340 同构，仅子空间换成 U8：
- 逐行剂量匹配：λ_i=d0_i/ds_i（d0=步 0 top-8 投影范数，ds=该步 top-8
  投影范数），臂 U8_dm×c∈{1,2,4,8}；
- rand 对照（3 维随机正交，剂量匹配×4 档，seed 4348+si）；
- 读出 cls_logits_batch，flip among valid（argmax(base)==ks）。
- 锚：P4340 top-3 臂值不可复现（子空间不同）——锚改为 base_med
  逐步 dev<0.05（P4342 同源）。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G-RAND**：rand@4× 均值 <0.15（违者降权登记）。
- **主门 ms8（steps1-4 flip@matched(c=1) 均值）vs P4340 gate c1
  （ms3=0.2176/0.2297）**：
  - ms8 ≥ ms3+0.15 → **RANK8_GAIN**（效能损失部分在第 4-8 维，
    top-3 截断混杂成立）
  - |ms8−ms3| < 0.10 → **RANK3_SUFFICIENT**（top-3 未截断主要信号，
    效能损失在第 3 维内/读出侧）
  - 其间 → **PARTIAL_RANK**
- 登记性：c8 恢复对照（vs P4340 c8=0.777/0.641）、U8 与 U_src 主余弦。

## 5. 失败动作

冻结文件缺失 → 中止；rand 门败 → RAND_FORCING_DOWNGRADE。
per-sentence flips 全落盘，report 含逐步全表。
