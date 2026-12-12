# COLOUR_C12_GLM9_BLOCKALL_PREREG_v1（E4a：READ-EXHAUSTIVE 跨族移植）

## 0. 定位
E4 跨族第一刀：把 C12（Phase 3795，Qwen3-4B）的全层 KV 阻断天花板探针移植到 GLM-4-9B。
C12 在 4B 上判 READ-EXHAUSTIVE（blockALL@L0-35 flip=0.000，教学效应 100% 经 KV 读取介导）。
本实验检验该中枢结论是否跨族成立。GLM 侧已有 E3 移植基础（P3775-3782：读出窗/写入窗/单元交换/CAP/W1-W2），
本实验补 KV 读取介导族的跨族证据。

## 1. 模型与快照
- 模型：GLM-4-9B（models/hf/glm4-9b-chat-hf，40 层，hidden 4096，vocab 151552，config 实测）
- 引擎：tests/glm5/kv_bf_glm9.py（BF16 层流，驻留 5.5 GiB，R-MET-52 已过——e3r/CAP/W 线同引擎）
- 单模型串行纪律：GPU 当前无其他任务。

## 2. 材料（跨族保真声明）
- 5 臂 × 80 物 × 2 帧 = 800 行。臂结构逐字继承 C12：base / near-k4 / near-k4-blockALL /
  near-k4-blockEL / near-k4-blockrndALL。
- 物体选择：GLM 原生先验来自 e3r_glm9_readout_v1/case_results.jsonl（逐案 11 色分数，
  195 族 × 2 帧），按 |margin| 排序取 top-80；wrong 色映射规则不变（(winner+5)%11）。
- 题面模板（PRE/SUF/FILLER）与 C7/C12 逐字同源（英文原样）；教学句 "noun is wrong." ×4。
- **分词器降级声明**：GLM tokenizer 与 Qwen 不同 → C7 input_ids 逐位锚不可用（R-MET-57 降级）。
  替代锚：① base/frame0 与 C7 锚子集重叠 family 的 prompt **文本**逐字一致断言（overlap≥10 才有效，
  overlap 计数入协议）；② GLM tokenizer roundtrip 800/800；③ C5 名词库 span 跨档断言（line 181）
  因分词器差异**移除**，改为 GLM tokenizer 重算后仅自查（n_span≥1）。

## 3. 窗位（R-MET-56）
- blockALL = L0–39 全层（40 层天花板探针，主判）。
- blockEL 晚窗 = **[23..27]**：GLM 数据驱动（e3r recall 曲线峰值 L24=0.55 / L23=0.44 / L26=0.34）。
- blockEL 早窗 = [2..6]：跨模型架构先验（4B/14B 早峰位置），声明为非 GLM 数据驱动。
- blockrndALL = 等宽伪随机 span@全层（机制对照，逐案 RAND_TAG 种子）。

## 4. 判决（与 C12 同门）
- 技术门：roundtrip 800/800；每臂首包 repeat 逐位相等；teach vs base logits 差>0；
  blockALL/blockrndALL 自 L0 分歧>0；blockEL 窗前==0、窗内>0。
- 基线硬门：base keep_prior ≥0.60，否则 NULL-BASELINE-ABSENT（E 集 NULL）。
- 主判：flip_ALL = flip(near-k4-blockALL)。
  - READ-EXHAUSTIVE（flip_ALL ≤0.20）→ E+1：KV 读取介导跨族成立（与 4B P-EXACT 合流）。
  - WRITE-RESIDUAL（flip_ALL>0.20 且 ≥flip_EL−0.10）→ E+1：GLM 存在非 KV 残余（跨族分化信号）。
  - MIXED-RESIDUAL → D16 报告。对照失效（flip(blockrndALL)<flip4−0.10）→ CONFOUNDED。
- **复制锚降级**：GLM 无 C11 归档 → flip4=0.7125 / flip_EL=0.325 仅作跨模型参考值报告，非门。

## 5. 功效
- 80 物 × 2 帧（C12 口径 n_required=79）；主判门 Δ=0.20（flip 差）。
- 运行预算：GLM 层流估 4–6× 于 4B（4B 实测 119s/800 行）→ 单段 ≤20 min，CAP=2400s。
- smoke=rehearsal=全 5 臂（门全 exercised，R-MTH-42）。

## 6. 范围与止损
- 只检验颜色域、GLM-4-9B 单快照、全层阻断归属。
- 本轮为 E4a；若 READ-EXHAUSTIVE 成立，后续 E4b 候选=C15 指针链 / C16 跨语言重键移植。
- 若 NULL-BASELINE-ABSENT（GLM 颜色先验不足 0.60）：不烧第二版材料，改用 e3r top-40 强先验子集
  重开一次（预算内最后一次），再失败则 G/E4a 记边界条件。

## 7. 记账
- E 集按判决 §4；校准成分不占名额。判决后不调阈值。
