# P6AC_TEMPLATE_SUPP_PREREG_v1

Phase 3938 — P6ac：fewshot 模板句式层压制机制（模板 token 几何效应分解：句式 vs 内容 vs token 集）。

## 背景
- P6y（3934）：query span attention 质量主体在 fewshot 模板 token（0.72-0.87），NOFEWS 臂 supp 全块归零（0.12/0.20→≈0）——拔河整体居于 fewshot 场。
- 未决：压制由 fewshot 的**哪个成分**承载——①句式/语法结构（token 顺序）、②内容语义（爷爷/教室等实体词）、还是③token 集本身（与顺序无关）？

## 设计（A/B 双词表，TRUE_L1 64 行配对，复用 P6x forward_cap 口径）
- **四臂**（仅改前缀，query 部分逐行不变；span 构造本地参数化前缀——防 p6c 闭包 FEWSHOT 陷阱）：
  1. FULL：自然 fewshot 前缀（对照）。
  2. TPL-SWAP：内容词换角色匹配的新词（爷爷→叔叔、奶奶→阿姨、教室→操场、菜园→花田、下棋→跳绳、浇花→扫地）——句式保留、内容换血。
  3. SHUF：FEWSHOT 全 token 固定随机置换（seed=39381，全局一次）——token 集保留、句式摧毁。
  4. NOFEWS：前缀删除（P6y 复现对照）。
- **指标**：各臂 supp(L)=r_iso0(L)−r_arm(L)，L∈{0..17} 全块（AM span 捕获）；ISO0（实体独跑）一次共享。
- **判决**（门沿用 P6y：±0.02/0.03，L4/L8/L12）：
  - V1 SHUF：|Δsupp|<0.02 全三点 → **SYNTAX-INERT**（token 集足够）；Δ≤−0.03 任一点 → **SYNTAX-REQUIRED**；否则 PARTIAL-SYNTAX。
  - V2 SWAP：|Δsupp|<0.02 全三点 → **CONTENT-INERT**（纯句式承载）；Δ≤−0.03 任一点 → **CONTENT-BOUND**；否则 PARTIAL-CONTENT。
  - V3 NOFEWS：supp≈0（|supp|<0.02 全三点）复现 P6y → 管道一致性确认。
- 预测（P6y 模板 token 质量 0.72-0.87、fewent 仅 0.004-0.06）：预期 CONTENT-INERT + SYNTAX-INERT 之一——若 SHUF 保留压制而 SWAP 也保留 → 压制=fewshot 存在性/长度级效应（tpl token 集层面）；若 SHUF 摧毁压制 → 顺序/句式本身是载体。

## 纪律
- 全局固定 pad（P6h 口径）；置换 seed 与臂定义跑前固定；BPE 断言（p3'[:len(p2')]==p2'）逐行；门 0.02/0.03 跑前固定；GPU 后台+stdout 落 .txt；判决绑定 supp 口径注记（P6x 双度量联署：同步报告 r 剖面）。


## v2 附录（B 词表 SHUF round-trip 失败后修订，A main 已跑一次作废重跑）
- 实测：decode→encode 非满射（B FEWSHOT 40 token→39，「是」「否」相邻重组为「是否」等 17 处）——字符串路径无法保 token 集。
- **SHUF 臂改 token-id 直通**：id 序列 = shuffle(encode(FEWSHOT)) ⊕ encode(query)，不经字符串；实体 span=[n_shuf+k]（前置断言 encode(query)[:len(encode(entity))]==encode(entity)，实测 A/B 128/128 通过）；捕获走本地 capture_ids（AM only，复制 p6x.forward_cap 循环）。
- 其余臂（FULL/SWAP/NOFEWS）维持字符串路径；freeze 顺延，A main 重跑。
