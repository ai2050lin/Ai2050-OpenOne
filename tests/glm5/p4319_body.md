# P4319 正文

## Phase 4319: M2 XMATERIAL LOO GENERALIZATION [2026-12-16 15:05]

### 判决

**qwen=XM_FAIL / gemma=XM_PASS（池化门），结构化精化=载被子空间按帧族条件化**。
PREREG v1（sha256 c01dba5e…aac3c251e，14:26 冻结）。装置：源子空间取自冻结
文件零重采（PCA3_SRC=P4314 states npz 的 D=H_d−H_r top-3 右奇异行；
CONF3_SRC=P4305/P4306 vectors.npz mains_k[last,1:4] GS 正交化；selftest 冻结锚
=与 P4315 报告主角度双模型 0.05° 内复现+能量占比 5e-5 内复现）。新材料=3 新帧
（F1=`{e}算{cls}`/F2=`人们将{e}归入{cls}`/F3=`{e}算不算{cls}呢？`，模板词面与
源量词/系词字符不相交）×6 有向类对×26 新实体（13 类各 lst[1:3]，与源 13 首实体
不相交）=468 对。

### 池化门值

| 臂 | qwen | gemma |
|---|---|---|
| pca3_src（主臂） | 0.4688（<0.50 判负） | 0.6856（PASS） |
| conf3_src | 0.4880 | 0.6550 |
| pca3_ins（同材料 top-3） | 0.5721 | 0.6987 |
| rand3 | 0.0000 | 0.0000 |
| full | 0.8942 | 0.9782 |
| ratio src/ins | 0.819 | 0.981 |

### 逐帧结构（核心发现）

- **陈述帧强迁移**：F1 pca3_src qwen 0.808/gemma 0.948；F2 qwen 0.657/
  gemma 1.000。跨材料（新帧×新实体）低维子空间在陈述系词族内成立。
- **疑问帧塌缩跨模型复现**：F3（算不算…呢）pca3_src qwen **0.013**/
  gemma **0.117**，conf3 同塌。qwen XM_FAIL 全由 F3 驱动。
- **零 GPU 重放诊断**（replay_perframe_diag.json）：F3 的 full 翻转
  qwen 0.974/gemma 0.987（高）+base_own_rate 0.974/0.987（自然态末列本就可
  读出类信息）→**读出位置伪影排除**；F3 delta 能量仍低维集中
  （top3 0.681/0.600，effdim 4.6/6.4 vs F1/F2 3.4-5.2）但**子空间换位**
  （src-top3 vs F3-ins-top3 主角度 qwen 38.3/67.8/76.2、gemma 9.3/60.1/67.1，
  vs F1/F2 的 11-25°）。
- **结论**：类条件 delta 在疑问帧中占据**另一个低维子空间**——非维度分散、
  非读出失败，是帧形态条件化的载子空间重定位。低维集中律 v3.35 精化为
  v3.36 候选：**载子空间按帧族条件化；陈述系词族共享一个子空间（跨帧族内
  迁移、跨材料、跨类对），疑问形态另置一个**。

### 理论含义与边界

- v3.35 三支柱中「泛化」支柱降级为**帧族内泛化**；「同维度竞争」支柱
  （P4314）与「几何重叠」（P4315）不受影响（均为陈述帧材料内检验）。
- 能量-行为分离二次确认：新材料池化 top3 能量 0.665（qwen）承载 0.47-0.69
  行为，F3 内 0.60-0.68 能量承载 0.97 full 行为——行为有效性再次不是能量
  的函数而是子空间对齐的函数。
- 边界登记：本相只测 3 帧×1 问句形态；「算不算…呢」的塌缩不能外推到一切
  疑问句；帧族→子空间的映射方向（什么形态特征决定换位）开放。

### 工程

- **batch_prep 潜伏 bug 修复**（本地化，不改冻结共享模块）：P45.batch_prep
  的 `width=((mx+7)//8)*8` 在最长句 token 数恰为 8 的倍数时 `mx<width` 断言
  崩溃（新材料命中；P4314 材料侥幸未中）。p4319/p4320 内置 batch_prep_safe
  （`((mx+8)//8)*8`，mx%8!=0 时与冻结规则张量逐位等同），selftest 加宽度规则
  陷阱。
- 先落盘纪律执行：states npz（pre-arm）→raw npz（pre-gate）→判决。
- qwen main 首跑 40s 崩于上述 bug（零数据损失，修复重跑 8m39s）；gemma 38s。
- 产物：tests/glm5/result/p4319_m2_xmaterial/（states/raw/report×2/
  replay_perframe_diag.json/console）；临时脚本 tests/glm5_temp/
  p4319_replay_perframe.py。
