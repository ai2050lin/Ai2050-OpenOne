# COLOUR_C11_Q4_COMBINED_PREREG_v1

## 0 定位
混合通路正检验。C9/C10 双轮 EARLY-PARTIAL（D16）：早窗 L2–6 阻断真实效应 ≈0.26–0.30，稳定低于单窗门 0.36（C10 达标功效 n=80/0.807 下 gain 0.2625，C9 的 0.350 为小样本高估）；C8 归档晚签名窗（L25–29，SIG@L25-FB）部分恢复 gain 0.2。假设：**4B 竞争=早晚分布式两通路**。本轮检验两窗联合阻断是否近全恢复。

## 1 设计
- **6 臂 × 80 物 × 2 帧 = 960 行**：base；near-k4（4 句错误教学）；near-k4-blockE（阻断教学 span keys@E 窗 L2–6）；near-k4-blockL（同键@晚窗 L25–29）；near-k4-blockEL（两窗联合）；near-k4-blockrndE（等宽确定性伪随机 span@E 窗，span 对照，机制与 C10 归档相同）。
- 窗位数据驱动常量（R-MET-56 精神）：E=[2..6]（C8 归档 dom 早层峰区，C9/C10 已检验）；L=[25..29]（C8 fallback 签名窗）。冻结于协议。
- 材料：rank 1–80；前 40 物 C7 逐位锚（R-MET-55/57 锚子集断言）；后 40 同模板新增（边际 ≥3.72）。
- 模型：Qwen3-4B BF16 单快照（kv_bf_qwen4，R-MET-52 已过）；freeze 显式覆盖快照字段（R-MET-57）。
- 技术门：roundtrip 960/960、repeat 逐位、teach 接线 >0；**blockE 层特异（窗前 L0–1 ==0、窗内 >0）、blockL 层特异（窗前 L0–24 ==0、窗内 >0）、blockEL 层特异（窗前 ==0、E 窗内与 L 窗内均 >0）**；基线硬门 base keep_prior≥0.60（R-MET-55）。
- 复制锚（报告非门）：flip(near-k4) vs C10 归档 0.7125；gain_E vs C10 归档 0.2625。

## 2 判决树（预注册，判决后不调阈值）
记 flip4=flip(near-k4)、gain_E=flip4−flip(blockE)、gain_L=flip4−flip(blockL)、gain_EL=flip4−flip(blockEL)。
1. 技术门未过 → TECH-FAIL。
2. 基线硬门败 → NULL-BASELINE-ABSENT（E 集 NULL）。
3. 对照失效（flip(blockrndE)<flip4−0.10）→ CONFOUNDED（E 集记 NULL，禁同子空间再开）。
4. **EXHAUSTIVE-TWO-PATH**：flip(blockEL)≤0.20 且对照全过 → E 集 +1 正账（4B 竞争通路由早晚两窗近全承载；与 C8 合并：4B=分布式两通路，14B=读取端集中）。
5. **ADDITIVE-MIXED**：flip(blockEL)>0.20 且 gain_EL>max(gain_E,gain_L)+0.05 → D16 报告（不占 E 名额不记 NULL；两窗各自部分贡献、可能存在第三通路如写入端）。
6. **SUBADD-REDUNDANT**：gain_EL≤max(gain_E,gain_L)+0.05 → E 集记 NULL（两通路独立模型在该子空间否定：联合不优于最优单窗，两窗可能读同一基底；禁同子空间再开）。
副报告：additivity = |flip(blockEL)−(flip4−gain_E−gain_L)|≤0.10（剖面，不作主判）。

## 3 功效
n=80（n_required=79 达标）；960 行按 C10 实测 800 行 118.7s 折算 ~143s；CAP=1200s。smoke=rehearsal=全部 6 臂。

## 4 范围（D10/D22）
只检验颜色域、Qwen3-4B 单模型、早+晚联合窗；EXHAUSTIVE-TWO-PATH 不推广跨模型。副终点 dom 曲线为剖面证据。阈值依据：0.20=可加预测 0.25 与 base 地板 0 之间的判别带（0.20 以下判定为「近全」；0.20–0.25 以上为可加带）；0.05 slack 与 C9/C10 主判门形式一致。

## 5 去重声明
中心 method 键 `unaided-colour-c11-q4-combined.v1` 与关键词查重，无同口径非失败运行后发射。
