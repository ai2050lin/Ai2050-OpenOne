"""Generate the common methods and estimates for the GPT5 record."""
from p4730_score import *
check_write(R,1<<28)
models=list(MODELS)
r=[read(R/tag/'stats.json')for tag in models]
i=[read(R/tag/'identity.json')for tag in models]
q=[read(R/tag/'competition.json')for tag in models]
p=[read(R/tag/'paths.json')for tag in models]
h=[read(R/'recheck'/tag/'result.json')for tag in models]
out=[];add=out.append
def ci(v):
    return f'{100*v[0]:.1f} [{100*v[1]:.1f},{100*v[2]:.1f}]'
def table(head,data):
    add('| 模型 | '+' | '.join(head)+' |\n|'+'---|'*(len(head)+1)+'\n'+'\n'.join('| '+lab+' | '+' | '.join(str(x)for x in data(j))+' |' for j,lab in enumerate(models)))
add("""### 测试目标

P4729 的余项参与抵消，但每对的写入方向不同。P4730 固定四个物理方向和剂量，问两株植物面对同一操作时，余项究竟抹去还是放大两株差异。再把作用追溯到末位状态、物名和其余前缀的缓存，检验 hs14 能否预报这种差异。

### 测试输入文本

用 P4535 美国目录。示例为新属、同色、三模型各自等长。模板为首行 United States.，第二行 Plant name:，第三行 {学名或俗名}，末行 {Reported 或 Usual} flower color:。实际第 10、11 行（零起）如下。

```text
United States.
Plant name:
Chaenactis santolinoides
Usual flower color:
```

```text
United States.
Plant name:
Chaenactis alpigena
Usual flower color:
```

对应俗名 Santolina pincushion 与 southern Sierra pincushion。问句不给颜色。取 385 属 442 对同属植物，其中同色 200 对、异色 242 对，每属每种关系最多一对。每模型 3536 个配对输入位置，去重 3364 题。另筛有同属异色对照的 1787 株双名植物，合并去重 8292 条自然题。含补齐 P4729 的旧预测训练行后共 8740 行。与 P4729 重合的 456 条自然题不作新证据。未见属相对 P4727 和 P4729 两套训练名单，未见问法仅相对预报器训练，未保证全历史独立。

### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF、Meta Llama-3.1-8B 基础版依次本机 CUDA FP32 分层运行，原 BF16 权重只读。B36、B36、B28 后取末冒号（本例 19、21、20，均从零起）。去掉该株最后一次 MLP 写入与同问法同名型两株写入均值的差，保留原入块状态与注意力。S 为如此得到的接收残差，含之前全部计算。加上或减去 P4729 固定四条旧轴，源自 P4727 花季和花色方向及其 Gate 正交分量的首右奇异向量再 QR。各模型剂量固定为 40.8093、2.93245、1.64680，正负号不随物体变。沿用冻结 W 的左奇异基 U，E=XUUᵀ，R=X−E。分别加回 E、R、X，不单独放大分量。另有两组各四条同范数随机轴。后三块只重算末位，前缀 K/V 来自自然前向，末位自己的 K/V 每层更新。

全体交叉整个前缀与 S，接收 S 的位置沿用缓存所在行。等长子集确认名称前后词元与位置完全匹配，才从另一株只取物名 K/V（N）。固定其余前缀 K/V（T，名称前公共且名称后包含问尾），再交换 T 和 S，通过两行互逆取齐八格，另做物名单换 K、V。物名 K 已按原位旋转。交换均为激活干预。全换是另一株的同操作条件，不能把这个恒等关系当作救援证据。真正的部分救援从全换端只加回一项，并做对称反向。未直接改动浅层或归因训练历史。

### 对照与判定标准

原样重放和中心回加最大误差须低于 .005。主预测目标为 137 个未见属、152 对（98 同色、54 异色）的 Usual 条件。以 P4729 固定四轴 Reported 学俗名共 452 个半差样本为训练，核岭系数 .75，字符 2–4 元、词片和长度作词形对照。物名均值与末位的两株单位差分别构成内积核 A、B，单位和核为 C、D。交互核 [A(1+D)+B(1+C)]/4 逐元素计算，和 (A+B)/2 等预算。hs0 的末位相同，差为零。hs0、8、14 预测均在运行 B14 前封存。真实状态只到对应层，不是从词嵌入自由递推。hs14 交互预测须同时胜零、词形、hs0、两单项与简单平均。严格身份要求同属同色、双名双问全对、每物两名称无共同词片、两物同名型等长，至少 30 属且个体差方向跨名优势胜错配和两组随机。各区间按属配对重抽 20000 次，三模型校正双侧 98.33%，未校正大量探索分项。

### 计算过程

Y 为正负干预的 15 词（十一色与四季）中心化 logit 半差。个体差 Δ=(Y_A−Y_B)/2，两株平均 C=(Y_A+Y_B)/2。实测例选第一条旧轴，Qwen 第一株白减黄在正向为 17.500055−16.157862=1.342193，反向为 17.744717−16.269230=1.475487。Y 的白黄对比为 −0.066647。只加 E 为 −0.052895，只加 R 为 −0.013808，和为 −0.066703。换 S 变 −0.06747，换 N 变 −0.06401，全换到第二株为 −0.06534。这个单项里换 N 的影响更大，故全组结论不能逐题照搬。原始数见 qwen/check.json。

有符号贡献为 Σ⟨Y_R,Y_X⟩/Σ‖Y_X‖²，个体列改用 Δ_R、Δ_X。负值指向抵消，正值指向增强，允许超过 100%。复原或零基线降误差为 1−Σ‖真值−估计‖²/Σ‖真值‖²。两个量不同。下列带区间数字单位均为百分比，非正确率。""")
table(['R 对整体','R 对个体','R 对十一色个体','E 复原个体','R 复原个体'],lambda j:[ci(r[j]['overall'][k])for k in ('all_netR','gap_netR','colorGap_netR','gap_E','gap_R')])
add('等长八格令 s,n,t ∈ {+1,−1} 分别表示 A、B 两侧的来源。S 项为八格平均 sY，N、T 同理，三方项取 sntY。对角半差严格等于 S+N+T+SNT，双因素乘积在反转三个符号时不变，因而抵消，不代表它们不参与单格计算。按各项对 Δ 的有符号投影报告。')
table(['等长属数','末位 S','物名 N','其余 T','三方','仅恢复 S 复原率'],lambda j:[r[j]['factorial']['equal']['genera']]+[ci(r[j]['factorial']['X'][k])for k in ('S','N','T','SNT','rescue6')])
add('只在物名 K/V 联合交换引起的变化内部重新分母，分解为单换 K、单换 V 与二者联合超额。另列全体只分接收状态和完整前缀时的投影。')
table(['单换 K','单换 V','联合超额','全体末位','完整前缀'],lambda j:[ci(r[j]['factorial']['nameKV'][k])for k in ('K','V','KV')]+[ci(r[j]['whole'][k])for k in ('S','prefix')])
table(['词形','hs0','hs8','hs14 交互','hs14 池化','hs14 交互胜平均'],lambda j:[ci(r[j]['forecast']['main'][k])for k in ('lex','cross0','cross8','cross14','pool14','vs_both14')])
add('行为筛查在 1787 株中找到 189 株目录例外，定义为剔除该株后同属另有至少三株且至少三分之二为不同于该株的同一颜色。扩大到含无俗名记录的无冲突目录时，149 株仍达例外条件。另需同属常规色也通过行为检验才算例外配对。两株均须学名、俗名、两问法十一色全对。目录常见色不等于模型自身先验。')
table(['双名双问合格株','同属异色整对','合格例外株','有常规对照的例外株','严格同色身份对','换两种句式仍通过异色对'],lambda j:[i[j][k] for k in ('pass_species','pass_pairs','n_exception','confirmed_species')]+[i[j]['paired']['strict']['pairs'],sum(x['all']for x in h[j]['results'])])
(R/'tables.md').write_text('\n\n'.join(out)+'\n','utf8')
