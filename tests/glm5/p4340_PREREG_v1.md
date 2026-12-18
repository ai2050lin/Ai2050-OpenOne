# P4340 PREREG v1 — src 剂量匹配臂（2026-12-16 21:01 冻结）

## 0. 查重

受信中心查询：本轮为 P4338 冻结 states（states_{model}_step{0..4}.npz）上的
零重采离线续分析，研究问题（生成态 src 死亡的剂量混杂闭合）为本项目首次
登记；无同类在跑或已完成测试可复用。GPU 预计 <5 min/模型，串行直接运行。

## 1. 问题

P4338 判决 RULE2_GEN_MAINTAINED 的硬伤（HANDOFF 登记）：steps1-4 的
src 自然剂量（median ||D@U_src.T||）147.6-209.1 vs step0 的 733.9
（≈3.5-5×降）。src 死亡（flip 0.808→0.026）存在两种解释：
(a) 几何切换——生成延续把状态移出 U_src 可写区（律 2 生成态解释）；
(b) 剂量混杂——通道仍在但自然剂量不足以压过更强的 base
（base_med 8.3→11.6-15.7）。
本相位用逐行剂量匹配臂 + 剂量阶梯闭合该混杂。f3 臂同构处理（f3_dm）。

## 2. 材料（全部冻结，零重采）

- P4338 states_{model}_step{si}.npz：Hr/Hd (156, W) float32，
  行序=P4319 F1（逐行断言 `(水果,动物,ents[0][2])` 起序）。
- U_src = P19.source_subspaces(model, last)；U_F3 = p4322 raw npz。
- 有效行集合与 P4338 一致：base=该步自然 Hr 的类词 logits，
  valid = argmax(base)==ks。

## 3. 设计

对每模型、每步 si∈{1..4}：

1. **逐行剂量匹配（主臂 src_dm）**：d0_i=||D0_i@U_src.T||（步 0 行 i），
   ds_i=||D_si,i@U_src.T||，λ_i=d0_i/ds_i（invalid 行也定义，统计仍限
   valid）。patch = Hr + λ_i·(D_si@U_src.T)·U_src——匹配后行剂量=步 0
   同行剂量。
2. **剂量阶梯（剂量响应）**：src_dm ×c，c∈{1,2,4,8}（相对匹配剂量）。
3. **f3_dm 同构**：基准剂量换成 f3 投影（d0f_i=||D0_i@U_F3.T||），
   c∈{1,4} 两档。
4. **非特异对照 rand_dm**：随机正交 3 维（seed 4340+si），剂量匹配到
   src 匹配剂量 ×4 档（最高档）一次。
5. 读出 P19.cls_logits_batch（与 P4338 位级同源），flip=argmax==kd
   among valid；同步登记 base_med 与实际达到剂量 med。

## 4. 门与判决（qwen 主判，gemma 登记性）

- **G0（锚）**：step0 自然剂量 src flip ≥ 0.60 且与 P4338 报告
  0.8077 差 <0.02（冻结复现锚）。
- **G-RAND（对照）**：rand_dm@4× 均值 flip < 0.15——大剂量非特异强制
  排除；违者全部 src 结论降权并登记。
- **G-RESP（剂量响应）**：src_dm 阶梯 spearman ρ(flip, log c) ≥ 0
  （每步），且 c=8 档均值 > c=1 档均值——通道对剂量有响应=存活证据。
- **主判决（steps1-4 flip_src@matched（c=1）均值 ms）**：
  - ms ≥ 0.30 → **SRC_DOSE_LIMITED**（P4338 几何切换判决降权：
    混杂未闭合，律 2 生成态面改判剂量受限存活）
  - ms < 0.10 → **SRC_GEOMETRY_SWITCH_CONFIRMED**（P4338 判决升级）
  - 其间 → **PARTIAL_DOSE_MIXED**（逐行分解报告）
- **f3 登记**：flip_f3_dm(c=1) vs flip_f3 自然剂量，增益 ≥+0.10 记
  F3_DOSE_GAIN（f3 亦剂量受限的旁证）；<+0.02 记 F3_DOSE_INERT。

## 5. 资源与失败动作

- 每模型 1×Engine，~36 个 156 行 last-layer logits 批；预计 <5 min。
- 任一冻结文件缺失 → 中止（不重采）；阶梯非单调不视为失败，登记后按
  主判决门判。
- report 含逐臂逐档原始 flip、剂量 med、valid 计数；per-sentence 原始
  flip 落盘 raw npz（冻结纪律）。
