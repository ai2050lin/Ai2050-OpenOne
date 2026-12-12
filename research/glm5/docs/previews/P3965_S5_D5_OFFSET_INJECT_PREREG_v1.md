# P3965 (S5/D5) 预注册：末期 MLP 补偿定位干预 v1 [2026-12-11 15:40]

## 背景与假说
3964 形态学：GLM 末期放大=MLP 集中型（L36-37 dm 峰，窗内 89.8%），Qwen 末层 MLP 增量（L37-38）反向抵消。假说 H：**末期 MLP 增量在账目上有功能**——GLM 的 KO 有益依赖 L36-37 放大（清偿假说）；Qwen 的 L37-38 反向增量是补救 attempt（补救假说）。

## 干预定义
offset 向量 off(l) = mean_rows[NAT out_l@pos0] − mean_rows[KO16 out_l@pos0]（32 句 pos0 列均值差，d 维）。注入臂在 block l 的 MLP down_proj 输出后对 pos0 列（(pos==0)&vb 判定）加 off(l)，即消除该层的 KO 净增量（均值意义上把该层输出拉回 NAT）。KO 恒为 HH 置零（GLM block 4 / Qwen block 6，3955/3962 协议）。

## 冻结输入
- off(l) 由 3964 同款 pos0_states3 捕获（NEUTRAL 32 句）现场计算，逐元素写入 report（d 维向量 md5 记录）。
- GLM loss 用 3955 冻结 CE 协议（`sh = vb[:,1:] & vb[:,:-1]` 双列有效掩码）；本 phase 重实现为 loss_forward_inj（加 off_layer/off_vec/ko_layer 参数），**必须先过锚门**：OFF=None 时 GLM NAT 逐位=4.0336、d(KO16)=−0.1078±0.005（G-D5d）。Qwen 侧 NAT=4.4013±0.002、d(KO16)=+0.0993±0.02（3964 锚）。

## 臂（每模型 teacher-forced，NEUTRAL 32 句）
GLM：NAT、KO16、KO16+OFF36、KO16+OFF10（对照层）、NAT+OFF36（注入自身对照）。
Qwen：NAT、KO16、KO16+OFF37、KO16+OFF38、KO16+OFF10（对照层）、NAT+OFF37（注入自身对照）。

## 门
- **G-D5d（协议对齐）**：如上锚值逐位/容差复现，不过则中止不判方向门。
- **G-D5a（GLM 清偿假说方向）**：d(KO16+OFF36) > d(KO16) + 0.05（消除 L36 放大使有益缩水）。反向（d 更负）⇒ 清偿假说证伪，「放大=有害残留传导」候选，如实登记。
- **G-D5b（GLM 层特异性）**：|d(KO16+OFF10) − d(KO16)| < 0.03。
- **G-D5c（Qwen 补救假说方向）**：max(d(KO16+OFF37), d(KO16+OFF38)) > d(KO16) + 0.03（消除反向增量使有害加重）。反向 ⇒ 「末层反向增量=伤害源」候选，如实登记。
- **G-D5e（注入自身低噪）**：|d(NAT+OFF36)| < 0.03 且 |d(NAT+OFF37q)| < 0.03。
- **G-D5f（Qwen 层特异性）**：|d(KO16+OFF10q) − d(KO16)| < 0.03。

## Part2（描述性，无硬门）：Qwen 负单元 readout 配对
top16 各单元 readout = down_proj.weight[r] → lm_head top-10 token。记录 4 个稳健负单元（r8/r10/r15/r16）vs 4 个最强正单元（r1/r2/r9/r14）的 top token；无对照基线不下强结论，仅登记供 THEORY v2。

## Part3（无 GPU）：THEORY_DECOMPOSITION_v2 增补行（结果出来后写）。

## 资源与纪律
- 单模串行 Qwen→GLM；预计 ≤35 min。左填充判据 (pos==0)&vb；smoke=NEUTRAL[:6] 全臂结构+锚方向检查（6 句锚不判逐位）。
- mean-shift 干预已知风险：offset 为均值向量，逐句同注入；G-D5e 控制其自身噪声。
