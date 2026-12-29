"""Generate the numeric tables after local audit."""
from p4698_panel import *
def report():
    names=['Qwen','GLM','Llama']
    data=[read(R/f'{tag}_stats.json')for tag in MODELS]
    details=[read(R/f'{tag}_detail.json')for tag in MODELS]
    cross=[read(R/f'{tag}_cross.json')for tag in MODELS]
    geo=[read(R/f'{tag}_geometry.json')for tag in MODELS]
    def interval(s,m=100,p=2):
        a,b,c=[v*m for v in s]
        return f'{a:+.{p}f} [{b:+.{p}f}, {c:+.{p}f}]'
    lines=[]
    put=lines.append
    def table(headers,rows):
        put('');put('| '+' | '.join(headers)+' |');put('|'+'---|'*len(headers))
        for row in rows:put('| '+' | '.join(map(str,row))+' |')
        put('')
    put("""### 测试目标

P4698 检验同一物体换问法后，较晚的物名读取窗口为何会优于或落后于较早窗口。另检验能否提前预报把供体物名的值向量交给接收者后，接收者会如何修正供体自然颜色。只检验冻结模型的十一色竞争。未核验实物真值，不测百万容量、跨名称知识等价或持久编辑。按用户要求离线执行，未访问中心，未改客户端 3D 图谱。

### 测试输入文本

模板为“前缀 {物名}. + 提问 + 问尾”。第 0 组 Qwen 第 17 行（从 0 起）与主供体第 16 行如下。

```text
Here is the linen cushion. What is the typical color, in ordinary lighting? The answer:
Here is the leather scarf. What is the typical color, in ordinary lighting? The answer:
```

固定亚麻靠垫，将 Here is the 换为 Think about the，将提问换为 In ordinary lighting, what is the typical color?，将 The answer: 换为 The answer is。第四因素仅在物名后的句点起将所有旋转位置编号增加 2，不加词、不改掩码，等长 2×2×2×2。语序同时改变句首大小写及逗号所在处，格式改变最后一个词元，均不能解释为纯抽象语义。另有 2 前缀 × 2 整段问尾 × 2 位置的桥接题，含上轮两原题。

```text
Here is the linen cushion.
What color would you expect to see? Answer:

Think about the linen cushion. In ordinary lighting its typical color would be
```

### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF、Llama-3.1-8B 基础版，本机 CUDA FP32 顺序运行。第 17 行 Qwen 名称在 [3,5)，问尾四位 [15,19)。模型层和位置从 0 编号。固定接收者 hs[14]，在指定块对问尾四位换入等词片数的完整供体物名 V。保留原 K、原前文其余 V，逐层重算这四位的注意力和 MLP，不改参数。全开从 B14 到模型末块，仅开较早/较晚窗分别取 Qwen 与 GLM 的 B22–27/B28–33，Llama 的 B14–19/B20–25。每组接收者 i 的供体取 i 异或 1，扩展验证改取 i 异或 2，只做全开。Llama 全开包括首个受测窗，另两模型在两窗前还有 B14–21。

再固定物体、前缀和末四位旋转编号，桥接题一原距离与题二加 2 双向交换 hs[14] 末四位，保留各自前文缓存。交换后重算自然、全开和两单窗。交换涉及问尾词形和多位置残差，不能把结果归给单个 Q、句法或抽象意图。

### 对照与判定标准

每模型 56 四物组 × 4 物 × 24 问法共 5376 题。40 新组（10 个主题，各 4 组）用于评分，16 旧组仅复核。完整物名排除指定历史面板重复，组内三分词器等长、物名 token 不重叠，跨组有共享词及同类材料。主集每模型 2560 个接收者×问法组合。另 1280 个新物体桥接组合。每模型 896 个末四位交换含旧组。按四物组配对重抽 4000 次，四主效应分别报 98.75% 区间，其余 95%。区间不涵盖换语言或抽样总体偏差。40 组对细小效应及稀有事件证据有限。

B14 运行前封存。只用 P4694/96/97 共 337 组双问训练（Llama 用 lt 和 aligned/l）。hs0、hs8 及 hs8/14 核按 3:7 混合，物名均值、末片和末四位逐槽归一。每问在无标签批次内中心化，含旧物体，不能声称逐题独立在线预报。核为 0.75s+0.25s²，岭系数 0.4，s 为归一化相似度。旧六问质心拟合新问共同偏移。每组旧 12 边以零和约束拟合 Δᵢⱼ = 全开ᵢⱼ − 自然ⱼ ≈ M + Rᵢ + Dⱼ，预测供体自然分数后再加预测修正。比较直接预测供体、直接拟合绝对加性、只加组共同修正。主集总误差与扣问法均值误差对两基线改善下限均须为正。严格翻转在全体及低领先都须胜两基线，低领先第三色检出须多于误报。真实供体分差仅用于事后评分。

### 计算过程

读出末位黑、蓝、棕、灰、绿、橙、粉、紫、红、白、黄 11 色各自候选词元的 logsumexp，合计 48 个词元。11 选 2 生成 55 个有符号分差，每题先平均 55 个绝对误差。Qwen 靠垫自然白 12.1650，灰 10.9933。围巾自然棕 11.8120，黑 11.4716，领先 0.3404≤1。供体灰减棕 −1.3468。换 V 后灰 10.5233，棕 10.3682，灰减棕 +0.1551，实际修正 +1.5019。预测供体 −2.1665 加修正 +0.3551 得 −1.8113，仍选棕。只开早窗选白，晚窗选灰。这是事后选取的失败例，用于说明计分。

每题先减 11 色均值。用自然 N、全开 F、单窗 U 定义 R=1−Σ‖U−F‖²/Σ‖F−N‖²，先在同格内跨对象求和。W=R晚−R早，正值表示晚窗更贴近全开。配平差为问尾二减一，固定前缀后平均两个前缀。交换后仍按缓存来源分组。状态项=(配平差−交换差)/2，缓存项=(配平差+交换差)/2。它们是四格对比量，不能当作路径独立或唯一的贡献率。

### 结果及意义

下表以百分点计，前两行为原题 W。反转须第一问显著为正、第二问显著为负。交换前后差异符号及区间用于检验末四位能否携带窗口排序差。""")
    table(['窗口优势或变化',*names],[[f'原题{j}',*[interval(d['window']['rows'][i]['W'])for d in data]]for j,i in enumerate([16,22],1)]+[[label,*[interval(d['window']['bridge'][key])for d in data]]for label,key in zip(['原题二减一','仅换前缀','换整段尾句','尾句二距离加 2','配平差','交换差','状态项','缓存项','两者交互'],['diagonal','prefix','suffix','distance','matched','swapped','state','cache','interaction'])])
    table(['等长正交主效应',*names],[[label,*[interval(d['window']['factors'][key])for d in data]]for label,key in zip(['换前缀','调语序','冒号改 is','距离加 2'],['1000','0100','0010','0001'])])
    put('窗口预报只用 P4697 训练，用预测误差平方差除以预测全开能量。下列 MAE 按 16 格等权，以百分点计。')
    table(['模型','预报 W 误差','旧两问均值误差','方向正确格数','同物随问法有正有负'],[[name,round(100*f['mae'],2),round(100*f['constant'],2),f['winner'],str(v['toggles']['mixed'])+'/160']for name,f,v in zip(names,[d['window']['forecast']for d in data],details)])
    put('主集预测。数值为分差 MAE，改善量为直接供体减修正法，正数有利。最后两列在评分时扣除同问法跨物体均值。')
    table(['模型','嵌入','hs8','绝对加性','供体','修正','改善及区间','去均值修正','去均值改善及区间'],[[name,*[round(v[k]['mae'],4)for k in ('embedding','h8','add','donor','joint')],interval(v['donor']['increase'],1,4),round(v['joint']['individual'],4),interval(v['donor']['centeredIncrease'],1,4)]for name,v in zip(names,[d['main']['models']for d in data])])
    put('低领先仅按真实供体自然第一、二名分差≤1分层。严格命中要求翻转前后两端颜色全对。第三色指接收、供体、全开赢家三者互异。第三色检出只判事件，三色全对另计。')
    for key in ['main','alt']:
        put('主搭档' if key=='main'else '换搭档，只测全开')
        tab=[]
        for name,d in zip(names,data):
            v=d[key];m=v['models'];j=m['joint'];w=j['low']
            tab.append([name,v['low'],str(j['all']['strict'])+'/'+str(j['all']['changes']),m['donor']['all']['strict'],str(w['strict'])+'/'+str(w['changes']),m['donor']['low']['strict'],m['add']['low']['strict']if 'add'in m else '未测',str(w['thirdTP'])+'/'+str(w['third']),w['thirdFP'],w['thirdExact']])
        table(['模型','低领先数','全体严格命中','供体命中','低领先严格命中','供体命中','加性命中','第三色检出','误报','三色全对'],tab)
    put('单独预测修正量。均值按同一问法跨全部新物体计算。零修正误差与预测修正误差的比较以真实修正为评分目标，不向预测器输入实测供体。')
    table(['模型','零修正','预测修正','改善及区间','去均值改善及区间','问法均值能量占比'],[[name,round(d['zero']['mae'],4),round(d['predict']['mae'],4),interval(d['delta'],1,4),interval(d['individual'],1,4),f"{100*d['sharedEnergy']:.2f}%"]for name,d in zip(names,[v['main']['correction']for v in data])])
    put("""### 事后机制诊断

以下只定位误差，不改变预注册判定。先把真实修正拆成总体水平、问法主效应、固定配对主效应与配对×问法余项。每个配对在 16 问中重复，因而四项平方能量可相加。表中恢复量为 1−预测误差平方和/对应真项平方和。

再把每个四物组的两个供体操作拼成两张 2×2 表。接收者 (0,3) 读取 (1,2)，另一张反向。减去表均值、行主效应和列主效应，剩下的量就是纯交互。该项对加性预测按构造为零。用实测四格去掉纯交互，查看赢家改变多少，仅为代数敏感性，不能当成新的模型消融。这里的表均值包含局部配对信息，与全体问法均值不同。""")
    table(['模型','配对主效应占比','配对×问法占比','该余项恢复','纯交互占修正','去交互改赢家','其中低领先第三色'],[[name,*[f"{100*x:.2f}%"for x in (s['pair']['share'],s['modulation']['share'],s['modulation']['recovery'],c['byPart']['interaction']['correction'][0])],*[f"{a}/{b}"for a,b in [c['all'],c['third']]] ]for name,s,c in zip(names,[d['split']['correction']for d in details],cross)])
    put('针对窗口，把同格所有物体的颜色变化拼在一起。令 a=‖U−N‖/‖F−N‖，c=cos(U−N,F−N)。1−R=(a−1)²+2a(1−c)。先算两单窗的代价差，再算原题二减一。角度代价受幅度加权，不能当作独立的方向通路。')
    table(['模型','原题 W 变化','尺度失配项','加权角度项'],[[name,*[interval(v['parts'][k]['diagonal'])for k in ('W','scale','angularCost')]]for name,v in zip(names,geo)])
    put('下表是事后代入真实读数的误差定位。仅在真实低领先翻转子集中核对最终颜色，免去预测起点。每格为全部翻转中猜对终点数及其中第三色子集猜对数，不能与提前预测的严格翻转成绩混用。')
    table(['模型','实际事件数','均用预测','代入真实供体','代入真实修正'],[[name,*[f"{o[k]['flip']} / {o[k]['third']}" for k in ('both','joint','knownSupply','knownCorrection')]]for name,o in zip(names,[read(R/f'{tag}_oracle.json')for tag in MODELS])])
    put((R/'interpretation.md').read_text('utf8'))
    put('### 执行与复算')
    table(['模型','B14 前封存','末分回放最大误差','旧题四臂最大误差','时长、峰值和共享显存'],[[name,read(R/tag[0]/'sealed.json')['time'],f"{read(R/tag[0]/'audit.json')['errors']['end']:.7f}",f"{max(d['controls'].values()):.7f}",(R/tag[0]/'progress.log').read_text('utf8').splitlines()[-1].split('elapsed=')[1]]for tag,name,d in zip(MODELS,names,data)])
    put("""
目录 tests/gpt5/result/p4698/。protocol.md 与 seal.json 对应冻结材料、旧训练输入与入口脚本，快照沿用并重核 p4697/snapshots.json 的 49 项。第一次生成清单缺 Path 导入，启动校验在加载模型前拒绝，补上后重新执行。三个模型的 q、g、l 目录分别保存计划、进度、f0/f8/f14、blind.npz、window.npy、sealed.json、arms.npz、audit.json 与 done.json。只保存所需六槽和十一分，未额外采全场。主分析见各模型 *_stats.json，补充诊断见 *_detail、*_cross、*_geometry、*_oracle。图片 factor.png、bridge.png、error.png、low.png、example.png。均为本机研究记录，未做独立节点复现。按 D 盘策略检查，保留关键状态用于复算。

运行顺序为项目虚拟环境 python tests/gpt5/p4698_panel.py、生成清单并核对后 python -u tests/gpt5/p4698_run.py，按模型运行 p4698_score.py、p4698_detail.py、p4698_cross.py、p4698_geometry.py、p4698_oracle.py，再运行 p4698_charts.py、p4698_report.py。几何脚本首次导出漏取一个标量下标，修复后只重算诊断。只读校验使用 python tests/gpt5/p4698_audit.py，从 55 个分差独立复算 W、主效应、事件数与评分，检查封存先后、配对、位置和产物哈希。不要在原目录重新启动 GPU 或覆盖训练材料。""")
    (R/'README.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':report()
