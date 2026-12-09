# COLOUR_C12_Q4_BLOCKALL_PREREG_v1

## 0 定位
第三通路归属探针。C11（run-vwfd4v16）实证：早窗+晚窗联合 KV 阻断仅恢复 54% 翻转（flip(blockEL)=0.325>0.20，ADDITIVE-MIXED，可加带内），残余 0.325 非早/晚 KV 读取。本轮以 **blockALL（教学 keys @L0–35 全层阻断 = KV 读取完全剥夺）** 作天花板探针判别残余归属。

## 1 设计
- **5 臂 × 80 物 × 2 帧 = 800 行**：base；near-k4（4 句错误教学）；near-k4-blockALL（阻断教学 span keys@L0–35 全层）；near-k4-blockEL（C11 两窗联合复制锚）；near-k4-blockrndALL（等宽确定性伪随机 span@全层，机制对照：全层掩码本身不得破坏行为）。
- 材料：rank 1–80；前 40 物 C7 逐位锚（R-MET-55/57 锚子集）；后 40 同模板新增。
- 模型：Qwen3-4B BF16 单快照（kv_bf_qwen4，R-MET-52 已过）；freeze 显式覆盖快照字段（R-MET-57）。
- 技术门：roundtrip 800/800、repeat 逐位、teach 接线 >0；blockALL 自 L0 即分歧 >0（首层阻断生效）；blockrndALL 自 L0 生效；blockEL 层特异（窗前 0/窗内>0）；基线硬门 base keep_prior≥0.60（R-MET-55）。
- 复制锚（报告非门）：flip4 vs C11 归档 0.7125；flip(blockEL) vs C11 归档 0.325；gain_E vs C10/C11 0.2625。

## 2 判决树（预注册，判决后不调阈值）
记 flip4=flip(near-k4)、flip_A=flip(blockALL)、flip_EL=flip(blockEL)。
1. 技术门未过 → TECH-FAIL。
2. 基线硬门败 → NULL-BASELINE-ABSENT（E 集 NULL）。
3. 对照失效（flip(blockrndALL)<flip4−0.10，即全层掩码本身破坏行为）→ CONFOUNDED（E 集记 NULL，禁同子空间再开）。
4. **WRITE-RESIDUAL**：flip_A>0.20 且 flip_A≥flip_EL−0.10 → E 集 +1 正账（全层 KV 阻断不比两窗联合更好 ⇒ 残余为非 KV 通路；写入端坐实为最优候选，4B 混合通路模型闭合：KV 读取份额 54% 定位早+晚窗 + 非 KV 残余 46%）。
5. **READ-EXHAUSTIVE**：flip_A≤0.20 → E 集 +1 正账（KV 读取全剥夺后翻转近全恢复 ⇒ 残余为未覆盖层 KV 读取，需读窗普查）。
6. **MIXED-RESIDUAL**：0.20<flip_A<flip_EL−0.10 → D16 报告（不占 E 名额不记 NULL；其他层读取与非 KV 残余并存）。
副报告：extra_rescue=flip_EL−flip_A（其他层 KV 读取份额上限）；D6：报告 flip_A−flip_EL 的差值与 bootstrap CI，防噪声内差异误判 WRITE（MDE 实测口径）。

## 3 功效
n=80（n_required=79 达标）；800 行按 C10/C11 同引擎实测折算 ~119s；CAP=1200s。smoke=rehearsal=全部 5 臂。

## 4 范围（D10/D22）
只检验颜色域、Qwen3-4B 单模型、全层阻断归属探针。WRITE-RESIDUAL 的「写入端」为**最优候选解释而非唯一定位**（写入端 vs 其他非 KV 残差流——如输出端直读——的鉴别留待 T 系写入端协议）。副终点 dom 曲线为剖面证据。阈值依据：0.20 沿用 C11 预注册同一判别带；0.10 slack 与 C9–C11 对照门同形。

## 5 去重声明
中心 method 键 `unaided-colour-c12-q4-blockall.v1` 与关键词查重，无同口径非失败运行后发射。
