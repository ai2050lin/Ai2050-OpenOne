# P2n 预注册：pythia-160m 自然语言域最小复现（domain-gen family 1/3）

Phase 3833。目标：三层分解（KV 定内容/先验定发射/几何被动印记）的全部证据目前来自颜色微域
（伪词+色词）。P2n 把材料换成真实自然语言词（物体名词+物质名词），检验理论的核心定量签名
是否外推：final-ln lens gap（'\n' − 最优目标词）与链式发射 acc 的强负相关（颜色域 P2e：−0.986）。

## 材料（材料闸前置）
- 物体名词 32 个（16 对 A/B），全部「␣+词」单 token：box ring book shoe lamp chair plate spoon
  towel basket mirror clock brush bottle glove button candle ladder whistle needle hammer pillow
  anchor barrel bucket cabinet carrot castle chapel feather fountain（32 个，seed 固定排序取前 32）。
- 物质名词 12 个（计分池，全部「␣+词」单 token、id 唯一）：bone iron glass paper stone wood
  canvas metal brick straw bamboo leather。
- 教学：`The {A} is made of {mat}.`；direct：`The {A} is made of {mat}.`；chain1 关系句：
  `The {B} is made of the same material as the {A}.`；filler 复用 P2b FILL 两条（纯自然语言）。
- prompt = 各句逐个加 '\n' + `Question: What is the most typical material of the {B}? Answer:`
  （与 P2b 模板同构，ASK_PRE 措辞改 material）。
- taught 物质按 seed=2026120818 均匀指派。N_PAIRS=16，groups ∈ {base, direct, chain1}（chain2
  不在本实验范围），共 48 case、每 ckpt 32 次 forward（direct 16 + chain1 16）。

## 口径
- acc（臂级）= 多步贪心（≤4 步）首个落入物质 id 池的 token == taught 的 case 数 / 16。
- gap（ckpt 级）= 32 case（direct+chain1）在末位 logits 的 mean(lg['\n'] − max_m lg[' '+mat])。
- taught logit（ckpt 级）= chain1 case 末位 lg[' '+taught] 的 mean（P2d 发射态对应物）。
- ckpt 集 = main + P2b 归档 scan_results 的 step 系列（155 个，与 P2i 同源）。

## 技术门（fail-fast）
1. 材料池断言：12 物质「␣+词」单 token 且 id 唯一（编码内 assert）。
2. roundtrip：48 prompt 编码解码逐字相等，bad=0。
3. argmax 决定性：每 ckpt case0 前向两次 top1 相等，bad=0。
4. ln 恒等式：hook 抓最后一层 block 输出 x，(γ·x̂+β)@dW 与模型 gap |差|<0.05（dW=W['\n']−W[best_m]，
   best_m 为该 case 最优物质 token；GPTNeoX final ln 带 bias β；hs[-1] 为 post-ln，pre-ln 须 hook——
   C9/P2i 教训跨模型复现）。
5. 无外部形状锚（新域无归档）；以材料闸+恒等式门替代，预注册明确此替换。

## 判决树（按序）
0. TECH-FAIL：任一技术门不过，禁解读。
1. MATERIAL-DEAD（D16，E 账本 0）：max direct acc < 10/16 或 max chain1 acc < 4/16——材料在
   pythia-160m 上不成立，ρ 禁解读。
2. REPLICATION-STRONG（E1）：ρ(gap, chain1 acc) ≤ −0.85 且 ρ(chain1 acc, taught logit) ≥ 0.85
   ——颜色域双签名（P2e gap-acc + P2d 发射态主导）在自然语言域同向复现。
3. REPLICATION-PARTIAL（E1）：ρ(gap, acc) ≤ −0.60（未达双门）。
4. DOMAIN-DECORRELATED（E1）：−0.60 < ρ(gap, acc) < 0.60——gap 签名为颜色域特异，理论外推失败。
5. MIXED（D16）：其余（含 ρ ≥ 0.85 同号反转、部分达标等）。
E 账本：E1 判决 +1；D16 不占。副报（剖面级）：frozen6（main/96000/101000/103000/104000/106000）
gap 与 acc 对照表；gap 序列与颜色域 gap 序列（P2i 归档）的 ρ（描述性，不进判决）。

## 用词约束
- E1 判决=规律剖面；「复现」限定为签名级（gap-acc 相关+发射态），非机制级全等。
- 域差异如实报告：颜色词在 P2b 任务内有显式「most typical color」先验通道，material 措辞给出
  物质通道——先验域不同是实验对象的一部分，不是混淆（去重重启混淆仍并列）。
- 判决消息惰性构造（P2k 教训）；logits=W@h（P2k 教训）；Python 用 .venv/Scripts/python.exe -u -X utf8。

## 预算
CPU 155 ckpt × 32 forward + 贪心步 ≈ P2i 量级（≤15 min）。产物 report.json + scan_results.jsonl。
家族预算 3 轮（D12）；本轮 domain-gen 1/3。
