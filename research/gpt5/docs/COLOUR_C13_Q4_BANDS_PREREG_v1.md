# COLOUR_C13_Q4_BANDS_PREREG_v1

## 0 定位
读取分布带扫描（模型闭合补全）。C12（READ-EXHAUSTIVE，E+1）实证：教学效应 100% 经 KV 读取介导（blockALL@L0–35 翻转完全消灭），早窗 L2–6（0.2625）+晚窗 L25–29（0.1875）仅承载 54%，其余 46% 分布于其他层。本轮以**六带均匀扫描**（blockB0..B5@[0-5]/[6-11]/[12-17]/[18-23]/[24-29]/[30-35]，各带 6 层）测各带独特读取份额，产出 4B 竞争读取分布全图。

## 1 设计
- **8 臂 × 80 物 × 2 帧 = 1280 行**：base；near-k4（4 句错误教学）；near-k4-blockB0..B5（阻断教学 span keys@各带）。
- 带位=均匀划分常量（完备覆盖，非自适应窗）；可加性由 C11（两窗严格可加）与 C12（blockALL=全带之和且翻转归零）实证背书 ⇒ 各带独特份额 share_i=flip4−flip(blockB_i) 可直加。
- 材料：rank 1–80；前 40 物 C7 逐位锚（R-MET-55/57 锚子集）；后 40 同模板新增。
- 模型：Qwen3-4B BF16 单快照（kv_bf_qwen4，R-MET-52 已过）；freeze 显式覆盖快照字段（R-MET-57）。
- 技术门：roundtrip 1280/1280、repeat 逐位、teach 接线 >0、六带臂层特异（带前 0/带内>0）；基线硬门 base keep_prior≥0.60（R-MET-55）。
- 机制对照由归档背书（C10 blockrndE、C12 blockrndALL，同一掩码机制）；复制锚 flip4 vs C10/C11/C12 归档 0.7125（报告非门）。

## 2 判决树（预注册，判决后不调阈值）
记 flip4=flip(near-k4)、share_i=flip4−flip(blockB_i)、closure=|Σ share_i − flip4|。
1. 技术门未过 → TECH-FAIL。
2. 基线硬门败 → NULL-BASELINE-ABSENT（E 集 NULL）。
3. **MAP-CLOSED**（closure≤0.15）→ E 集 +1 正账（读取分布图闭合；与 C12 READ-EXHAUSTIVE 合并=4B 混合通路模型最终闭合：份额直加=总翻转）。
4. **MAP-SUPERADD**（Σ share_i>flip4+0.15）→ D16 报告（带间共享读取被重复计数）。
5. **MAP-SUBADD**（Σ share_i<flip4−0.15）→ D16 报告（带间非加性交互，须逐带联合臂再定位）。
副报告：各带份额与排名（分布图）；单带份额报告 bootstrap CI（D5/D23）。

## 3 功效
n=80（n_required=79 达标）；1280 行按 C11 实测 960 行 140.8s 折算 ~188s；CAP=1200s。smoke=rehearsal=全部 8 臂。

## 4 范围（D10/D22）
只检验颜色域、Qwen3-4B 单模型、读取分布带扫描；分布图为 4B 特性不推广跨模型。阈值依据：closure 门 0.15 与 C9–C12 主判门 slack 同形（份额量化噪声带）。副终点 dom 曲线为剖面证据。

## 5 去重声明
中心 method 键 `unaided-colour-c13-q4-bands.v1` 与关键词查重，无同口径非失败运行后发射。
