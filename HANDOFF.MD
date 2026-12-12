# HANDOFF — GLM5 可解释性研究交接（2026-12-11）

> 本文件供任何接手的 agent 快速接管研究。现役唯一研究记录 = `research/glm5/docs/AGI_GLM5_MEMO.md`（约 207 万字符，逐 phase 追加，**只 append 不改写**）。本文件是索引与纪律摘要，细节一律回 MEMO。

## 1. 项目概况
- 仓库：`D:\AI2050\Ai2050-OpenOne`（git 管理，最近提交 24741e9b9「20261211」）。
- 对象：GLM4-9B（本地 `models/hf/glm4-9b-chat-hf`），40 块 × 32 头，hidden 4096。
- 研究主线：LLM 内部几何/机制的可解释性实验队列（P5 线 = 属性抑制键侧主导；P6 线 = is-a/B 线的上下文压制动力学；理论轮 P3925/3926 = 基底无关智能理论）。
- GPU：单卡 16G，实验均为分钟级，必须后台运行。

## 2. 现役纪律（五段式，每轮必走）
1. **查重**：读 MEMORY.md + MEMO 相关段，确认无重复实验。
2. **取号**：`python tools/memo_phase.py next --target glm5 --title "..."`（号段目前到 3940，下一号 3941 起）。
3. **预注册**：`research/glm5/docs/P6xx_*_PREREG_vN.md`——设计、臂、判决门（数值门跑前固定）、seed、纪律条款。发现设计错误在冻结前改 v2 并记录错误原因。
4. **selftest → freeze → smoke → main**：
   - selftest 全 CPU 合成用例（必须含折平衡断言、边界用例）；
   - freeze：`cp xx.py xx.py.freezeN.bak && sha256sum | tee tests/gpt5/result/xx_freezeN.sha256`（冻结后任何改动重走 selftest+freeze+smoke，序号递增）；
   - smoke：小样本 GPU 验证管道完整性（smoke 单类陷阱：r 平凡 1.0/0.0 不进判决，只验证管道）；
   - main：`.venv/Scripts/python.exe -u -X utf8 tests/gpt5/xx.py main > tests/gpt5/result/xx_main.txt 2>&1`，**后台运行**。
5. **判决 → MEMO append → daily log → MEMORY.md**：
   - 判决如实按预注册门记录（门未过就记未过，post-hoc 现象单独标注）；
   - MEMO 格式：`## Phase NNNN: title (VERDICT) [date]` + `### 小节` + `#### 预注册与执行/结果/结论/next`；
   - daily log：`D:\AI2050\Ai2050-OpenOne\.workbuddy\memory\YYYY-MM-DD.md`（append-only）；
   - MEMORY.md：`D:\AI2050\Ai2050-OpenOne\.workbuddy\memory\MEMORY.md`，**≤3000 字符硬限**，每轮末校验。

## 3. 关键文件
| 路径 | 内容 |
|---|---|
| `research/glm5/docs/AGI_GLM5_MEMO.md` | 现役唯一研究记录（全部 phase 详情） |
| `research/glm5/docs/P6*_PREREG_*.md` | 预注册文档 |
| `tests/gpt5/p6*.py` | 实验脚本（freeze .bak 同目录） |
| `tests/gpt5/result/` | 冻结 sha256、smoke/main 输出、report.json |
| `tests/glm5/kv_bf_glm9.py` | Engine（模型加载/forward/attention/KV） |
| `tools/memo_phase.py` | 取号工具 |
| `.workbuddy/memory/MEMORY.md` | 项目长期记忆（≤3000 字符，综合 v6.14） |

## 4. 可复用机件（写新实验先看这些）
- `tests/gpt5/p6x_mlp_carrier.py`：`true_material(mod, model, smoke)`（TRUE_L1 64 行材料，A=p6c_isa_expanded / B=p6h_seed_replication 双词表）、`forward_cap(model, prompts, spans, labels, blocks, need_full=, ko_map=, iso_centroids=)`（AM/MD/AD/HH/AA 捕获+span 级 KO，`r_of`/`cent_simple`）、`entity_span_prefix`（BPE 前缀编码 span 口径）。
- `tests/gpt5/p6y_att_supply.py`：手工 GQA attention 概率分解（位置组质量份额）；参数化 FEWSHOT 的 span 构造器。
- `tests/gpt5/p6z_read_decode.py`：per-head z 捕获→o_proj 映射回 4096；分层折+折内中心化 NC 解码。
- `tests/gpt5/p6aa_entity_decode.py`：类分层折（类内显式分组，防 unicode 排序漏类）。
- `tests/gpt5/p6ac_template_supp.py`：token-id 直通四臂材料（FULL/SWAP/SHUF/NOFEWS）+ 本地 capture_ids。
- `tests/gpt5/p6ad_commonmode.py`：公共模分解四指标（cm/eta²/有效秩/cos(m,类质心)）。
- `tests/gpt5/p6ae_recovery_neurons.py`：单前向逐行神经元贡献 + 混合矩阵 KO 协议。
- Engine API 注意：`attention` 返回未合并 z 布局 `(nn, width, H, hd)`，KO 后须 merge 回 4096；sdpa 不返回权重，需手工复算。

## 5. 当前理论状态（综合 v6.14，细节回 MEMO 3940 末）
1. L2-16 词类抑制=键侧主导；2. L20-24 门控开+绑定；3. L32-36 承载窗（L32 read=五 head {13,4,8,26,5} 特化）；4. L37-38 旋转=内容依赖主动旋转、双域、算子分立（定案）；5. 监督重写跨域；6. 知识域提交点 L32；7. 条件化齿轮分化定案：属性词=早键侧词位排斥；疑问词=句法空位/结构层（四环闭环：token 非必需→表示→read 伴随→KO 无害；read 五 head 非内容载体=P6z 反向定案、dlogit=弥散+弱内容+答案 BOOST=P6ab）；8. 知识网络几何：θ 退出判据集（θ/l* 跟词表）；9. **压制动力学（最新主线）**：词内计算平台+上下文压制=逐块 attention-MLP 拔河；拔河能源场=fewshot token 集存在性（「有场即压」，内容/句法均可换=P6ac）；L4 巨量 delta=近秩 1 公共模巨模（类量级调制=P6ad）；神经元级不对称=压制弥散 vs 恢复集中跨类共享 29×（P6x/P6ae）；10. 双度量联署纪律：几何度量（eta-squared）与解码度量（held-out NC）须一致才可说「表示丢失 X」（三例：P6w cat span、P6t 口径、P6aa 实体 span；FULL≫ISO 而 r 不变=上下文线性化/重排非信息增益）。

## 6. 下一步队列（3941，MEMO 3940 末为准）
1. **L4 公共模巨模身份**：与 HH 高激活神经元/恢复子网的关系；上下文坍缩的因果 KO。
2. **恢复子网解剖**：29× 共享集的块内位置、与 L32 read 五 head 的关系。
3. **P6ab BOOST 机制**：五 head KO 后答案 logit 反升（+0.137）的通路。
4. **P6z 追随**：dlogit 内容来源的 PLACE 特异性。
- 远期：生成步时序算子（B6 长句重排）、嵌套几何公理化、算子复合律、可塑性组装数学（P3926 缺口：G 成/T 缺生成步/C 缺头级/组装缺）。

## 7. 硬事实与方法论陷阱（新实验设计必读）
- 地板：检索 0.3333 / 两对象 1.0 / 加法 1.0 / is-a 0.917 / 语句 1.0。消融测容量、patch 测读出；margin 先行≠commitment。
- **forward_blocks(b0,b1)=range 半开**；(b,b)=空转静默捕获嵌入；捕获自检门：状态量 std>0+范数>5，delta 量（MD/AD）只可用 std>0（范数 0.2-6 属正常）。
- θ_min 须 SVD 秩截断；注入尺度逐 site 校准；mean-replacement 须幅度匹配对照；大维置换禁 eigh（质心 SVD）；|cos| within/cross 有维数伪影；n<d R² 无判别力（held-out+错配基线）；n×n Gram 核替代 d×d 解。
- 异质宽度材料固定全局 pad（p6h prepare_fixed）——encode_batch 只 pad packet 内 max，全局 width 索引会越界。
- eta-squared 每类 1 点平凡 1.0（组级口径）；几何判决绑定标签口径；smoke 材料先滤 ptype 再切片（[:16] 再过滤只剩 1 行的坑）。
- **解码折混淆=第一陷阱**：fact 生成序嵌套循环（fact=k=16s+4a+p，奇偶≡p）× stride 折共线——类内显式分层折+selftest 折平衡断言标配；B 词表 unicode 排序同类聚集会漏类→NaN 质心；全体均值中心化有折间泄漏（折内 train-only 中心化）。
- **decode→encode 非满射**（BPE 重组）：token 集保持设计须 token-id 直通+实体前缀稳定性预验证。
- dlogit 全词表均值高底噪：家族分解+RAND 对照+带符号方向三件套；top-Δtoken 表是噪声定性快检。
- 方向对齐分析须配公共模分解（per-row 恢复方向投影混淆平移与类靶向）。
- KO 索引=span 位置×神经元外积广播；逐类 KO 单类 r 退化（混合矩阵协议）+16× 稀释注记；贡献计算用单前向逐行 numpy（分前向 GEMM 分包噪声 0.9-4.6%）。
- fewshot 恒为固定前缀（A=香蕉/沙发水果家具 4 例、B=章鱼/台灯动物家具 4 例），14/16 类无同类 fewshot 实体——设计 G1 类集合前先查材料。

## 8. 本机环境缺陷（Windows）
- bash shim 坏⇒补丁一律文件化（python - <<EOF 改写文件后 py_compile 验证）。
- 长命令 stdout 会丢⇒重定向写 `.txt` 再 Read。
- Python：`.venv/Scripts/python.exe -u -X utf8`。
- GPU 长任务必须后台（run_in_background）+ TaskOutput 等待；**禁止 shell `&` detach**。
- 任务链中途失败：清 output 目录+重跑（report.json 可能是旧值）。
- CPU selftest 不覆盖 GPU 路径（捕获布局/索引 bug 只在 smoke 抓）。
- 贪心 scorer 覆盖 hook 缓存⇒前向后快照；skew exp 用 exp(λ)；forward 包 no_grad。
- np.int64 不能直接 JSON 序列化（转 float/int）。

## 9. 接手动作清单
1. 读本文档 + `.workbuddy/memory/MEMORY.md`（综合 v6.14）。
2. 读 MEMO 最后 3 个 phase（3938/3939/3940）确认 latest 状态。
3. `python tools/memo_phase.py next --target glm5 --title "..."` 取号开新 phase，按第 2 节五段式执行。
4. 每轮结束：MEMO append → daily log → MEMORY.md（≤3000 字符校验）。
