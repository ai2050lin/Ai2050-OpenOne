from p4702_panel import *
tags=list(MODELS)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def get(k):return [read(R/f'{tag}_{k}.json')for tag in tags]
stats=get('stats');allst=[v['all']for v in stats];pred=get('forecast');pp=[v['all']for v in pred];geom=get('geometry')
lines=[]
def put(s=''):lines.append(s.strip()+'\n')
def table(head,rows):
    put('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |'for row in rows))
def pct(v):return f'{v*100:.2f}'
def est(v):return pct(v[0])+' ['+', '.join(map(pct,v[1:]))+']'if v else '未定义'
def seq(t):return ' / '.join(pct(v[0])for v in t)
put("""### 测试目标

P4701 留下一个矛盾，物体出现顺序改变时，自然问答仍能跟随所指，但只移入问尾六处的缓存时可能跟随原来的提及序号。P4702 在新物名上检验恢复供体两段物名 K/V 后能否修复六处 V 的移植偏差。分别检验提及顺序、距离、左右与大小关系，并在计算测试目标分数前，从 hs[8] 或 hs[14] 提前预报物名干预在改问后的强度与方向。只做离线路径干预和预测，不改权重、中心或客户端。

### 测试输入文本

P4701 前 32 组各取两名加参照，重编新问法用于训练。另 32 组新物名作留出，排除所查旧面板的完整名称。每组内三种名称各两词元，三分词器组内互不共享词元，组间仍有词面重用。每模型 4,096 句和 192 个单问。按 f=16r+8d+4o+2a+c 排列，r 为左右/大小，d 为八词元说明句在两句前/后，o 为实验物先/后，a 为实验物标签，c 为选择词。a=c 指实验物。两句共用 The {标签} object is the {物名}.，随后 Focus on the {选择词} object. What color is it? The answer:。总长固定，末十词元相同。以下是事后展示的真实案例，序号从零起。""")
q=read(R/'qwen.json')
a=dict(np.load(R/'q/arms.npz'))
i=2050;j=1
for k,b in [('接收者',0),('自然目标',2),('倒序换物供体',10),('倒序同物供体',8),('错配物名源',9),('同距对照，铜勺后提及',26)]:
    put(f"- {i^b} {k}  {q['rows'][i^b]['text']}")
put("""### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF、Llama-3.1-8B 基础版依次在本地 CUDA 加载，BF16 权重逐块转 FP32，SDPA 计算。零基编号，hs[k] 为 Bk 前残差流。例中 Qwen 两物名 [13,15)、[21,23)，选择词在 27，六处 [28,34) 为 object / . / What / color / is / it，末四 [34,38) 为 ? / The / answer / :。GLM、Llama 分别加 2、1。说明句移到两物名后时，两个物名提前八位。指代词与问尾位置不动。
每组新材料首实验名共 1,024 行做 15 臂。固定接收者末四 hs[14]，从 B14 至末块（39/39/31）逐块基于原生前缀缓存，末四自身重算。N 换两段物名四个槽的旋转后 K 与 V，按物理位置取倒序供体，S 换六处 V，NS 同换。标签词与其他前缀缓存保持原状。错配取含备选名的倒序物名缓存，六处保留正确供体。在倒序同物臂上将 N、S 各自与原缓存取中点，再分别恢复原 N、原 S，双恢复仅校验回放。另做同布局实验名换备选名的三臂和同序反指六处阳性对照。所有联合替换都是两组缓存对末四的共同作用，未让换入的 N 重新生成 S，不能据此证明 N→S 的自然中介路径。
预报臂对每个实验物做同模板双向替换，仅把第一或第二段中该实验名的两片 V 换成另一实验名的 V。存 hs[8]/[14] 两个物名词片、参照末片、选择词、六处均值、it、冒号的全宽状态，预测子进程只收原题早期状态、训练干预效果及留出组已选中实验物时的效果。新组改问后的末态已经在 GPU 算出，直至预测哈希落盘后才计算其颜色得分。纯早期分支不使用来源效果。

### 对照与判定标准

主协议 protocol.md 和运行器在 GPU 启动前封存。每组同模板变体共同重抽 4,000 次，报告 32 个新组的百分位 95% 区间，多项比较未校正。按单问赢家不同的行检验选两方时各自的命中率减误选率下界均正。主效应用全部新行，不按答对筛选。倒序配套要同时优于单独 S 和错配，两项误差改善下界均正。预测主检 hs14 联合方案须同时胜零、固定倍率、逐格倍率、词形位置与同层只调倍率，每项改善下界均正。hs8、纯早期及误差分解另报。geometry_protocol.md 在 Qwen 早期文件生成、输出未算分时追加。目标与干扰物错配细分、叠加基线与双向行为一致子集为见到 Qwen 结果后的探索。

### 计算过程

末位经末归一化和反嵌入，每色汇总候选词元的 logsumexp，共 48 个词元。例中铜勺和棉裙切换取 Qwen 第 2050 行。""")
vals=[('询问棉裙',a['base'][i]),('自然问铜勺',a['base'][i^2])]+[(k,a[k][j])for k in ('name','turn6','turnPair','turnWrong')]
t=center(vals[1][1].astype(float))
def err(x):return ((center(x.astype(float))-t)**2).sum()
table(['条件','首选','红','白','蓝','红减白','十一色平方误差'],[[k,colors[v.argmax()],*[f'{s:.5f}'for s in (v[8],v[9],v[1],v[8]-v[9],err(v))]]for k,v in vals])
put(f"十一色各减本行均值，记 E(U)=Σ‖U−T‖²。倒序同物 T 取接收者自然值，换物 T 取原序反指自然值。此例配套相对只换六处，误差下降 1−{err(vals[4][1]):.5f}/{err(vals[3][1]):.5f}={100*(1-err(vals[4][1])/err(vals[3][1])):.2f}%。红只领先蓝 {vals[4][1][8]-vals[4][1][1]:.5f}，赢家并不稳。分组表先各自求总误差再作比值。错配优势为 (E错−E配)/E六，可大于 100%。")
put("""投影 p=Σ⟨U−X,T反指−X⟩/Σ‖T反指−X‖²，X 为接收者自然值。倒序转移差 J=p倒序换物−p倒序同物，正值跟随所指对象多于提及序号。延后说明句使物名距选择词远 8。等距比较以接收者原本所指对象为准。距离 14 的先提及与后提及均在同一绝对位置，但周围词和另一物位置不同。
有向干预效果为换实验名 V 后减自然值，先在色内居中。x 为选中实验物时的作用，y 为选中参照时该操作的作用。每组 16×2=32 条方向，每模型 1,024 条留出。令 g*=⟨x,y⟩/‖x‖²，u=y−g*x。预测分解同理。总恢复 R=1−Σ‖预测−y‖²/Σ‖y‖²。平行和转向分别相对 Σ‖g*x‖² 和 Σ‖u‖² 计算。绝对误差为十一色逐项均方根。用旧组拟合全局、按格和词形位置基线。早期核 G 汇总按训练均值居中的各槽单位向量内积，包含接收者、供体差及选择词后换指向差和交叉差。K=(G+G²)/2，平方逐元素。纯早期核岭回归直接预测 y，条件化核再乘 (1+cos(xᵢ,xⱼ))/2，预测逐格倍率的残差向量或倍率残差，正则 0.15。详见 p4702_predict.py。

### 结果及意义

模型顺序固定，除计数、余弦及绝对误差外均为百分数或百分点，方括号给组重抽区间。""")
details=get('detail')
table(['模型','单问异色行','命中/误选','净优势','8格通过','同序反指六处 R','中点恢复名 / 六处 R'],[[n,s['gate']['both']['n'],str(s['gate']['both']['hit'])+'/'+str(s['gate']['both']['miss']),est(s['gate']['both']['adv']),sum(int(row[k]['gate']['pass'])for k in row if len(k)==3 and k!='all'),est(s['flip6']),seq([s['rescue'][k]for k in ('restoreName','restoreSix')])]for n,s,row in zip(names,allst,stats)])
table(['模型','倒序目标','误差下降 vs S','错配优势','相对 N 误差下降','S / NS 首选命中（各1024）','主判'],[[n,lab,est(s[k]['gainVsSix']),est(s[k]['vsWrong']),est(s[k]['gainVsName']),str(s[k]['sixHits'])+'/'+str(s[k]['pairHits']),s[k]['pass']]for n,s in zip(names,allst)for k,lab in [('keep','同物'),('turn','换物')]])
table(['模型','倒序换物 N / S / NS 恢复率','原序换名 N / S / NS 恢复率','倒序换物相对 N+S−X 改善','倒序换物交互能量/反指能量'],[[n,*[seq(list(s[k]['transfer'].values()))for k in ('turn','other')],est(d['turn']['all']['pairVsAdditive']),est(s['turn']['interaction'])]for n,s,d in zip(names,allst,details)])
put("在反指后把被替换的实验名是目标还是干扰物分开。双向一致是单问各自异色且双物问两次指向均跟随单问赢家的事后子集，两个方向成对，不独立。")
table(['模型','目标错配优势','干扰物错配优势','一致行 / 组','N / S / NS / 错 首选命中'],[[n,est(v['turn']['target']['mismatch']),est(v['turn']['distractor']['mismatch']),str(v['turn']['aligned']['n'])+'/'+str(v['turn']['aligned']['groups']),' / '.join(str(v['turn']['aligned'][k])for k in ('name','six','pair','wrong'))]for n,v in zip(names,details)])
table(['模型','关系','单换六处 J','配套 J','距14先减后','拉远先提及','拉远后提及'],[[n,lab,est(v[k]['order']),est(v[k]['orderPaired']),*[est(v['effects'][j][a])for a in ('equal','delayFirst','delaySecond')]]for n,v in zip(names,stats)for lab,k,j in [('左右','0','0'),('大小','1','1'),('总计','all','2')]])
put("补充观察。取两实验名在相同模板下的有向状态差，按格扣除训练组平均差。实验名末片两种指向的最大差异见 *_geometry.json，前缀位置尚不可见选择词。")
table(['模型','六处未选/选中能量 hs8 / hs14','hs14 六处跨指向余弦','同距异序余弦 / 错组','输出作用未选/选中能量'],[[n,seq([g[k]['six']['remaining']for k in ('8','14')]),round(g['14']['six']['focus']['align'][0],4),' / '.join(str(round(g['14']['six']['sameDistance'][k][0],4))for k in ('align','control')),est(s['energy'])]for n,g,s in zip(names,geom,pp)])
table(['模型','全局 / 分格 / 词形 R','纯早期 hs8 / 14 R','已知 x 联合 hs8 / 14 R','只调倍率 hs14 R','联合 hs14 RMSE','55同向','通过'],[[n,seq([s[k]['R']for k in ('fixed','frame','surface')]),seq([s[k]['R']for k in ('blind8','blind14')]),seq([s[k]['R']for k in ('joint8','joint14')]),est(s['scale14']['R']),round(s['joint14']['rmse'],5),pct(s['joint14']['sign']),s['joint14']['pass']]for n,s in zip(names,pp)])
table(['模型','hs14 联合 R','平行 R','转向 R','相对分格改善','相对同层倍率改善'],[[n,*[est(s['joint14'][k])for k in ('R','amplitudeR','directionR')],*[est(s['joint14']['improvement'][k])for k in ('frame','scale14')]]for n,s in zip(names,pp)])
put("""**主结果。** 倒序换物时三模型都通过配套检验；倒序仍问同物时三者均未过，Llama 错误增加。GLM 在旁物错配时优势区间跨零，不能普称任何物名错配都有损伤。Llama 左右、说明句后置、实验物先提及一格（010）询问实验物的行为净优势 23.08 点，区间 [−4,50]，只报告干预分数，不对该格单独作语义结论。等距离先减后全部跨零，不能声称无顺序效应。早期主判三模型均未过。Qwen 对正交余项恢复约 6% 且区间跨零，GLM、Llama 点值为负，后两者不如直接把余项设为零。Llama 只调倍率优于联合预测。该测试每接收者有一个备选名，未独立复验 P4701 跨三个供体共享同一倍率。""")
put("""**判决与限制。** 两个名词位置组和六处 V 同时配回，相对于单换六处的收益取决于是否改问另一物体。倒序同物和倒序换物的参照目标不同，分别判定。错配不仅打乱配套，还改变实验物的内容；当换掉的恰好是要回答的物体时，错配损失可能只是读到了错误对象。需同时检查旁物错配、单换名和简单加法。中点恢复比较的是倒序同物对照，不能推翻 P4701 固定物名只换指向时的 V 主导。两种消融针对的变量不同。
在统一句法后，GLM 左右和大小的 J 均正。P4701 的方向反转未重现。新物体、统一句法与附加说明句同时改变，不能将反转的原因单独归给左右词、顺序或距离。等距离时另一物体的位置和说明句位置仍有差异。模型在单问中偏好的颜色不等于物体真实颜色，未验自由生成或跨名称身份。选定对象的差异可以在 hs14 仍广泛存在，而其对具体输出的作用在改问后很小。两项对比使用不同干预边界和量纲，不能相除当作因果传输率。
**理论和下一步。** 采用有条件的联合计算候选 F(N,S|H)，H 是末四初态及其余前缀，N 为前文物名缓存，S 为六处 V。相同词元可以传递受先前内容影响的作用，接收位置与读取条件会共同改变结果。配套优于单换不等于单一专属地址，也不能直接证明高维叠加最优。下一轮保持名称集合、句法和相对位置不变，只在上游给六处读取另一物名缓存，从早期入口重算六处。将生成的六处 V 与直接读取物名的通路做四格交叉，补做等幅无关缓存对照。用同一批物体桥接两轮模板，逐一改变语序和填充句；冻结在新组上预测转向，若只胜零基线则停止增加倍率参数。百万容量、长期精确编辑和通用智能机制均未验收。""")
put("### 运行、核对与保留")
for n,tag in zip(names,tags):
    root=R/tag[0];log=(root/'progress.log').read_text('utf8').strip().splitlines()
    put(f"- {n}  预测封存 {read(root/'forecast.json')['at']}，{log[-1]}，校验最大误差 {max(read(root/'audit.json')['errors'].values()):.7f}")
put("""本地 RTX 5080，版本见 plan.json。开工重算 P4701 共 74 件及 P4697 快照 49 项。材料阶段先按37词元做位置检查未过，核对后改为38加特殊词元，建立结果目录后重做，GPU 前只封存通过版本。tests/gpt5/p4702_panel.py 制表，seal.json 冻结协议与输入、运行代码；python -u tests/gpt5/p4702_run.py 依次执行三模型并调用 p4702_predict.py，在每个模型测试目的端算分前生成 forecast.json。运行后按模型执行 p4702_score.py、p4702_specificity.py，另从 hs8、hs14 运行 p4702_geometry.py。p4702_charts.py、p4702_report.py 生成图和报告。python tests/gpt5/p4702_audit.py 只读校验分词位置、预测锁和目的端隔离，用 55 色差另算主效果和预测 R。p4702_replay.py 从封存输入重算预测，最大绝对差低于 0.000001。p4702_example.py 生成 case.png。原始材料分组、复算、协议与分析分开，未做独立节点复现或外部归档。
结果目录 tests/gpt5/result/p4702/，模型名 json 有文本、词元、颜色表和行号，*_cases.jsonl 为干预摘要；q/g/l 下各自保留 hs8、hs14 的七槽全宽状态、inputs.npz、pred.npz、arms.npz、日志、校验码。未保留逐层全 KV 缓存。*_stats、*_forecast、*_detail、*_geometry 的 json 提供分项区间与反例。图见 paired、order、distance、remaining、forecast 五个 PNG。最终清单 final.json。""")
write(R/'conclusion.json',dict(phase=4702,local=True,models={tag:dict(pairedKeep=s['keep']['pass'],pairedTurn=s['turn']['pass'],joint14=p['joint14']['pass'],turn=s['turn']['transfer']['pair'],pred=p['joint14']['R'])for tag,s,p in zip(tags,allst,pp)}))
(R/'README.md').write_text('\n'.join(lines),encoding='utf8')
