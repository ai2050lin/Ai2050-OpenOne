# COLOUR_P2E_PYTHIA_NEWLINE_PREREG_v1

Phase 3824 | CPU（pythia-160m，fp32，单模型逐 ckpt 串行；OMP 限 4 线程与 GPU 队列并行） | 材料=P2b build_cases 逐位复用

## 问题（P2c 遗留，MEMO 排队项）
P2d 判 EMISSION-STATE-DOMINATED-CHAINPEAK（E1）：谷点 top-1='\n'（发射位压过色词），失败谱系=谷沉默。遗留机理问题：'\n' 压制是 **"Answer:" 问句格式先验**（格式特异，换续写位应解除）还是 **发射态整体保守化**（状态特异，换位置不解除）？P2c 聚合层信号矛盾：step96000 cont 0.3125 > std 0.0（救援），step103000 双零（不救援）——聚合无分布级证据，需逐 token 读出裁决。

## 设计（6 ckpt × 4 prompt 格式 × 32 chain1 案例 = 768 前向）
- ckpt 集沿用 P2c：main / step96000 / step101000 / step103000 / step104000 / step106000。
- **谷/峰预分类锚定 P2c 归档（chain1_std acc，预注册即冻结，不得重derive）**：谷=step96000/step101000/step103000（<0.10）；峰=step104000/step106000（≥0.28）；main=中间带。
- 4 prompt 臂（均为 chain1 真解引用材料，P2b 逐位）：
  - std_teach：P2b chain1 prompt（"…Answer:" 收尾）
  - std_wo：去 teach 行（格式同、无 KV 内容）
  - cont_teach：续写格式 `The A is col.\nfiller\nThe B is`（无 "Answer:"，颜色词应紧随 is）
  - cont_wo：`filler\nThe B is`
- 读出（末位单步，非贪心）：top-1 token 分类（color/nl/other）、taught margin、best-other color margin、'\n' logit、color mass（11 色最大 logit）。
- nl 判据：top-1 id 属于 {'\n',' \n','\n\n'} 的 id 集（编码实测登记）。

## 判决（谷 ckpt、teach 臂为主判）
1. **FORMAT-RESCUE（E1 剖面）**：谷 ckpt 的 color_top1_rate(cont_teach)−color_top1_rate(std_teach) 的均值 ≥ 0.25 → '\n' 压制="Answer:" 格式先验（R-MET-55 家族第三例，问句格式特异性）
2. **STATE-SUPPRESSION（E1 剖面）**：谷 ckpt |diff|<0.10 且两位置 color_top1_rate<0.30 → 发射态整体保守化（P2d 强化，非格式特异）
3. **SPLIT-VALLEYS（D16）**：谷内部分化（部分救援部分不救援，如 96000 vs 103000）→ 谷=异质态，需逐谷分型
4. MIXED-PARTIAL（D16）：其余

## 副报（无硬门）
- 6 ckpt 上 (nl logit − best color logit) 与 chain1_std acc 的 Spearman 相关（剖面）。
- teach_effect 与 P2c 归档 teach_effect 的一致性锚（材料逐位同源断言：std_teach 前向的 top-1 贪心 4 步结果与 P2c chain1_std 计分复算一致率=100% 断言，抽查全 32 例）。
- 峰 ckpt 同表并列（D25 全剖面）。

## 混淆与对策
- cont 格式本身改变 KV 读取窗（P2b 已证 cont 格式 chain2 双峰迁移），故 std/cont 对比同时改变格式与位置——救援效应只支持「格式/位置复合因素参与发射竞争」，不区分二者（如实并列；区分需第三格式臂，本轮不开）。
- 单步 top-1 与 P2c 贪心 4 步口径不同：以一致性锚断言校准（top-1 色词命中是贪心命中的充分条件）。
- 谷/峰分类来自 P2c 归档（n=32，抽样噪声如实并列，MDE≈0.17）。

## 功效
n=32/格；color_top1_rate MDE≈0.17（D19/D23）；救援门 0.25 power≈0.8（单侧，谷 3 ckpt 合并 n=96 时 MDE≈0.10）。768 前向 pythia-160m CPU 估 ≤15 min。无冻结链（CPU 轨道，P2c 模式）。

## 止损
单轮判决；一致性锚失败（复算不一致）→ TECH-FAIL 记账，禁解读。
