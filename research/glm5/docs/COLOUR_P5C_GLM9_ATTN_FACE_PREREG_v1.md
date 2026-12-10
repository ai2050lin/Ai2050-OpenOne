# COLOUR_P5C_GLM9_ATTN_FACE_PREREG_v1.1

v1.1（smoke 后、launch 前修订）：Pass B 门方向修正——阻断是移除信息，效应为
margin **下跌**：adj = (med_rand − med_asked)/sd_rand ≥ 3 且
flip_asked > max(flip_rand, flip_sham)。其余同 v1。

Phase 3861 ｜ E2（干预，含观测 Pass A）｜ GPU ｜ 依赖：P3i（3851）材料+meta、P5a（3859）roster（参照）、kv_bf_glm9

## 0. 动机（Phase 3857 三联之③）

P5a 证明通路带骨干神经元读出子空间承载色构型（M3 14–20σ）而存储带读出缺席
（0.8–2.1σ）。缺口：存储带的色几何**由什么写入**、答案如何**检索**。候选通道=注意力
（QK 匹配+V 搬运）。本轮直接测量：①同头跨 ask 的 QK 匹配谱（ask 依赖的词位注意）；
②KV 阻断窗（遮蔽答案位对属性词位的注意，测行为依赖）。R-MET-56：先测 dom 曲线，
窗位数据驱动并冻结于协议；fallback 标签随判决携带。

## 1. 对象与材料（冻结）

- 材料：P3i 264 prompts（66 item × 4 ask，全因子）。
- 词位 span（token 级，offset mapping 定位）：ground_color（grounding 句中色值词）、
  ground_size、ground_texture、attr_name（问句中被问属性名 color/size/texture）、
  noun（名词全部 token）。combined ask 的 attr_name=三个属性名并集。
- 读出位：last position（Answer: 后）。

## 2. Pass A：QK 匹配谱（观测）

- 每块 b∈{8,12,16,20,24,28,32,36,38}、每头（32 头）计算答案位注意力分布
  （GQA 展开，masked softmax），取对 span 的质量。
- 统计量：每头 asked-span advantage A_h,b = mass(asked span) −
  mean(mass(other attr value spans))；跨 ask 对比（同 item 四 ask）。
- 零分布：item 内置换 ask 标签（保持结构），n=200。门：存在头 adj ≥ 3
  且 dom 峰层位记录（供阻断窗选择）。

## 3. Pass B：KV 阻断窗（干预）

- 窗位规则（数据驱动、冻结于 launch 前）：取 Pass A 中 asked-span 质量层剖面
  的峰区（dom ≥ 0.5×峰值的最高两层）+ sham 窗（峰区外固定一层）。
- 臂：block_asked（遮答案位对 asked value span 的注意）、block_other
  （遮非 asked value span，内容对照）、block_rand（等长随机 span）、sham
  （asked span 于 sham 窗）。每臂全序列重跑（P3l 机器，无 KV 缓存）。
- 统计量：色词元 logit margin 变化 Δ 与 flip 率；零分布：block_rand 对照 sd；
  门（v1.1）：adj_drop = (med_rand − med_asked)/sd_rand ≥ 3 且
  flip_asked > max(flip_rand, flip_sham)。

## 4. 判决（冻结分支）

- RETRIEVAL-VIA-ATTENTION：Pass A 过门且 Pass B 过门（至少一窗）——答案直接
  经注意力从词位检索，投递通道=KV 匹配。
- ATTENTION-BYPASS：Pass A 过门而 Pass B 全不过——头看词位但答案不依赖该检索
  （与 P5a/b MLP 载体一致：写入经注意力、读出经 MLP 骨干）。
- NO-ASK-LOCKED-HEADS：Pass A 不过门。
- MIXED（D16）。

## 5. 工程纪律

- selftest：①span 定位（offset mapping 对已知句逐 token 核对）；②GQA 展开
  注意力恒等式（手算小例）；③mask 遮蔽机器（合成张量核对列遮蔽仅影响答案行）；
  ④判决分支；⑤材料/span 交叉断言（每 prompt 五类 span 均非空）。
- GPU 一次一模型（P5b 之后启动）；预计 < 1.5h；进度逐包打印。
- freeze 后改动重走四段；每段独立查退出码。
