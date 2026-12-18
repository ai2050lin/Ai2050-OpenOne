### 定位

P4301 AX4 qwen 格（PARTIAL）清账相：P4273/P4285/P4289 写入端口径移植 qwen3-14B。取号 4303，PREREG v1 冻结 sha=5988dafb…（v1.1 修正 sha=a865eb26…）。GPU 53min（5 capture 臂，kept=176 对/excluded=32）+ 零 GPU replay。

### 判决

**QWRITE_L1MIXED_MODENOSPEC_NA**——AX4 qwen 格维持 PARTIAL（受限维度具体化）：否定链 C + 写入层 L39 与 glm 同 + 集中度 MIXED（0.4716 vs glm 0.911 CONCENTRATED）+ **写入场谱平坦（PR=0.000，top4 spec 0.146/0.087/0.067/0.042）+ 模式-类绑定弱（k1 最大 |bind|=0.054）+ 模式 KO 广谱非类特异（perm p=0.148）**。

### 关键结果

- **L1 画像**：L_write=39（|pair-diff| w_mlp 峰值层，与 glm 相同末层）；top-64 |w_neuron| 份额 0.4716=MIXED——**写入集中度是模型特异的**（glm 91.1% 集中 vs qwen 47% 弥散）。
- **G-CONS 仪器口径修正（PREREG v1.1）**：P4285 守恒门（wn vs bf16 mlp_out 投影）在 qwen 中带层受 bf16 大数相消噪声支配（L28-30 实测 rel 0.15-0.30、L28 符号翻转）——**块内 f32 重算基准与 wn 路径恒等至 3e-6（数学确证）**；主门改 L_write 层 f32 抽查（实测 1.29e-6 PASS），全带 bf16 dev 降级登记项。P4285 门在 glm 的通过依赖其高信噪比结构；此为 P4285 口径在 bf16 对消结构上的适用边界，非管线错误。
- **G-MODE**：k1@肉类 diag red=+0.2242（KO 64/17408 神经元→绑定类写入减 22%，效应不小）但 off 组广谱同向（交通 +0.42/水果/花卉/蔬菜 ≈+0.22）→ diag-off 差异 p=0.148 未过——**qwen 模式=准全局而非类特异**（与 glm P4290 k=0 准全局枢纽呼应，但在 qwen 是主形态）。
- **G-RAND**：rand KO max red=0.0025（diag 的 1%），KO 装置因果有效（方向特异强），特异性缺失不是装置失效。
- bind 谱（KO 前独立定义）：k0=肉类 −0.101/k1=肉类 +0.054/k2=乐器 −0.097/k3=鸟类 +0.082——身份信号弱。

### 事件记录

main 分析段 KeyError（乔木类 pair 被 qwen 分词全排除→class_red 缺 key）崩溃于 raw 落盘后——**先落盘纪律生效，GPU 数据零损失**；零 GPU replay stage（AutoTokenizer CPU 过滤重建 kept+npz 重放分析）完成判决。乔木/哺乳动物 n=0 登记为材料覆盖缺口。

### 理论影响

**写入算子形态是模型特异的**：glm=低秩模式×支撑集（尖锐谱+清晰类绑定+类特异 KO），qwen=MIXED 弥散+平坦谱+弱绑定+准全局 KO。「模式×支撑集门控合作」是 glm 的实现形态，不是跨模型普适——AX4 的存在性向量登记为形态分化维度（与 AX6 读出竞争 [C,C,C]、AX7 传播保守 [C,C,C] 的跨模型普适形成对照：**读出/传播规律跨模型，实现形态模型特异**）。

### 严格审视（问题与硬伤）

① partners 从 qwen 角度矩阵计算（近/远配对可能与 glm 不同）——材料句不完全同套，类组级对比合法但逐 pair 不可比；②乔木/哺乳动物类覆盖缺口（13→11 类有效）；③K_SUP=64 沿用 glm 绝对量（qwen inter=17408 下比例更稀疏）——若按比例放大（~224）谱结构可能更清晰，未测；④bind 阈值无（argmax 即绑定），弱绑定下 k1 身份可靠性有限——但 G-MODE 用 perm 检验不以 bind 强度为门，判决稳；⑤单 seed SVD 符号约定不影响 |bind| argmax。

### next

① 理论 v3.32（并入 P4297/P4299/P4300/P4301/P4302/P4303：读出/传播跨模型普适 vs 实现形态模型特异的分化图景+公理表+传播三分谱）② qwen 全槽析因（AX2 qwen 格）③ M2 最小性主检验（SAE 基线后；输入含 P4303 qwen 写入场平坦谱）④ 类词槽 vs unembedding 行 cos（零 GPU 旧账）⑤ 哺乳动物非配对设计另号。
