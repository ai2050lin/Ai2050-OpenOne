# P3i 高秩多属性材料采集（GLM-9B 全层）预注册 v1

- Phase: 3851（memo_phase next 待取，target glm5）
- 数据: 新采集（GPU，GLM-9B，264 prompts，预计 <10 分钟）
- 脚本: `tests/gpt5/unaided_colour_p3i_glm9_hrank_collect.py`
- 上游: P3g（3848）§4 高秩材料设计（跳过条款执行，本轮启用）；P3h（3849）PLANE-FREE——低秩 11 点构型下 R 欠定+弥散，坐标架问题需更高秩材料。

## 1. 科学问题

- H-ready：多属性组合材料（颜色×尺寸×材质）的文本陈述使 item 构型高秩化——中心化 cross-cov σ2/σ1 ≥ 0.3（P3g 预设门）在颜色（10 维构型）与尺寸（2 维构型）双属性成立，材料可支撑骨架/扰动场分解与坐标架重检。
- H-flat：属性陈述不足以形成高维构型（如模型对造词名词的属性绑定不稳定）——材料无效，需重新设计。

## 2. 材料设计 v2（对 P3g §4 的必要修订，冻结）

P3g gen_material 的模板不含属性陈述（"What is the most typical color of the kont?"）——item 的属性组合不在文本中，颜色构型无文本来源，σ 门原则上不可达。v2 修订：**每条 prompt 先陈述全部属性，再提问**：

- grounding: `The {noun} is a {color} {size} {texture} object.`
- 问法 4 种（P3g 冻结的 ask 族）：color / size / texture / combined。
- 66 组合（11 色×3 尺寸×2 材质）× 4 问法 = 264 prompts；造词名词沿用 P3g NOUNS（22 词轮转，避免真词记忆）。
- item 身份 = (color, size, texture, noun)；ask = 读出条件维度。

## 3. 采集与管线（冻结）

1. kv_bf_glm9.Engine（GLM-9B bf16 streaming，单 GPU 单模型），right-padded causal 前向，BATCH=12，WIDTH 自适应。
2. 采集：**全层**（hs[0]=embedding 输出，b=0..39 块输出）最后位置隐状态，fp32；末位 logits（fp16）。落盘 `tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect/activations.npz`（约 180MB+logits）。
3. CPU 验证分析（同脚本）：
   - 每属性构型（类=属性值；item=66）：颜色 11 类（中心化 10 维）、尺寸 3 类（2 维）、材质 2 类（1 维，σ 比值无意义，单列能量剖面）。
   - 主判：L39、(color-ask, combined-ask) 双臂、**臂内中心化** cross-cov σ2/σ1：color ≥ 0.3 且 size ≥ 0.3 → READY。
   - 剖面：per-layer σ2/σ1（L0/L20/L39）；texture 1 维构型能量占比；同 item 跨 ask 状态余弦（条件化扰动幅度）。

## 4. 判决树（冻结）

- **HRANK-READY**（E1）：color 与 size 双属性 σ2/σ1 ≥ 0.3（L39 主判）。
- **HRANK-WEAK**（E1）：仅 color ≥ 0.3。
- **HRANK-FLAT**（E1）：color < 0.3——材料无效，登记设计缺陷，回炉。
- 门缘表述纪律：达标但余量 <10% 相对时报「门缘达标」。

## 5. selftest（冻结）

1. 材料生成器 v2：66 组合完整性、4 问法渲染、属性出现在 prompt 文本中（断言 color/size/texture 词均在 prompt 字符串内）、名词唯一性。
2. σ2/σ1 机器：合成高秩构型（颜色构型 10 维+尺寸构型 2 维叠加）→ 双属性门过；合成单属性（尺寸缺失）→ WEAK/FLAT 分支。
3. 判决分支惰性。
4. tokenizer 往返：prompt encode/decode 无损（抽 8 行）。

## 6. 预算

GPU 前向 264 prompts（~33 packets）预计 <10 分钟（RTX 5080，P3f 14B 44 packets 7 分钟参照）；CPU 分析 <2 分钟；磁盘 <300MB。3 小时门内，无需授权。
