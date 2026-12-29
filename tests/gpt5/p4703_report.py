from p4703_panel import *
tags=list(MODELS)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def get(k):return [read(R/f'{tag}_{k}.json')for tag in tags]
stats=get('stats');allst=[v['all']for v in stats];tr=get('trace');details=get('detail');gates=get('gates')
lines=[]
def put(s=''):lines.append(s.strip()+'\n')
def table(head,rows):
    put('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |'for row in rows))
def pct(v):return f'{v*100:.2f}'
def est(v):return pct(v[0])+' ['+', '.join(map(pct,v[1:]))+']'if v else '未定义'
def seq(t):return ' / '.join(pct(v[0])for v in t)
put("""### 测试目标

P4702 直接搬入自然物名缓存和自然问尾六处 V。P4703 改成只给六处读取换过的物名，让它们自己产生 V，交叉打开和阻断直接读物名的通路。测两个问题。六处重新生成的差异能否为直接通路补充特定内容？原物体不再被询问时，差异在生成时变小，还是同一差异在被读取时影响减小？全程本地，不接触中心、不修改权重或客户端。

### 测试输入文本

复用 P4702 后 32 个已开封组，每组三个物名，实验名 A、同位置替代名 B、固定参照物。每组三模型分词均为两片且组内不共享名词片。每模型 2,048 条自然题（A、B 各 1,024），每个 A 题 14 个末端分支。没有新增独立样本。A→B 是受控换名，A 和 B 是不同物体。模板为两次 “The {left/right 或 small/large} object is the {name}.”，两句前或后加“This is a description of two objects.”，再问“Focus on the {cue} object. What color is it? The answer:”。5 个二值条件为关系、说明句位置、物体先后、物体标签与选择词。两条自然题只改 A 的两个词片，反指时只改选择词。例子为事后展示，统计不依赖其表现。""")
q=read(R/'qwen.json');a=dict(np.load(R/'q/arms.npz'))
for label,i in [('原句',118),('自然换名',119),('改问参照物',116),('改问参照物并换名',117)]:
    put(f"- {label}（本轮 {i}，P4702 第 {i+2048} 行） {q['rows'][i]['text']}")
put("Qwen 例中山羊耳朵和玻璃盘的两词片在 [5,7)，选择词 large/small 在 27，参照物为苹果果肉。首选仅表示模型偏好，没有实物颜色判定。")
put("""### 修改方案

本机 Qwen3-14B、GLM-4-9B-Chat-HF、Llama-3.1-8B 串行，原始 BF16 权重逐块用 FP32 CUDA SDPA 运算，零基编号。对 A 的末十个固定词元，前六处为 object / . / What / color / is / it，后四处为 ? / The / answer / :。末四从原句 hs[14] 起重算到 B39、B39、B31。Qwen 六处为 [28,34)，末四为 [34,38)，GLM 加 2、Llama 加 1。
D 直接读取。末四每层将原 A 物名两处的旋转后 K 与 V 换成同位置 B 的自然缓存。没有更换参照名，P4702 的物名干预含两个物名，不能直接比较。I 间接读取。独立复制六处的原始词嵌入，从 B0 开始每层仅对六处可见的 A 物名两片换入 B 的 K/V，六处之间逐层正常自注意和 MLP 重算，其他前缀仍取 A 的自然缓存。把重算支路在 B14 起各层生成的六处 V 交给末四，六处 K 仍为 A。注意力读取改变本层输出，最早到下一层才改变该位置的 V。独立做 K 单换、V 单换、起点推迟至 B8/B14、同组反指增量互换和等幅版本、下一组同格等幅增量及完整自然六处 V 对照。
四格 00 原样，10 只开 D，01 只开 I，11 同开。对 11 将任一路钳回原缓存即单路消融，从该格恢复通路即救援。同一四个端点不重复计数。没有删除整个注意力头。其余前缀、末四初态、其他六处通路均固定，未把该干预视为穷尽换名效应。

### 对照与判定标准

主协议 protocol.md 在新端点产生前固定。重用旧单问的模型偏好做行为资格检验，仅在两问首选异色行比较指定物体与误选物体，选任一方的净优势 95% 区间下界均为正才能作该格行为解释。全部 512 个实验物选中行做主分析，512 反指行测抑制。32 组配对重抽 4,000 次，报告百分位 95% 区间，未校正多重比较。明确区分作用方向与颜色真值。
R11 至少 80% 且下界正支持高保真。R11−R10、R11−R错配联合下界均正支持 I 有增量，R11−R01 下界正支持 D 有增量。错配取下一组同格相同位置的生成差，逐样本逐层匹配六处整体范数。抑制以未选/选中效应能量比的上限低于 1 判定。固定两种来源的增量需分别通过。其他分支用于解释主结果。diagnostic.md 在第一模型输出前补登记来源与接收的对数分解及稳健性检查。

### 计算过程

末位冒号经末归一化、反嵌入后，在 48 个候选词元内逐色 logsumexp 得十一色向量。下表示原始分数。逐行扣色均值后，原样为 X，自然 B 题为 T，干预端为 Y。R=1−Σ‖Y−T‖²/Σ‖X−T‖²。汇总用组内能量求和，未对每题的 R 作平均。非加性交互 J=Y11−Y10−Y01+X，简单加法为 Y10+Y01−X。""")
i=59
z=[(k,a[k][i])for k in ['baseReplay','direct','indirect','joint','wrongJoint']]+[('自然换名',a['base'][2*i+1])]
t=center(z[-1][1].astype(float))
def err(x):return ((center(x.astype(float))-t)**2).sum()
table(['条件','白','绿','灰','白减绿','十一色首选','十一色误差平方'],[[k,*[f'{s:.5f}'for s in (v[9],v[4],v[3],v[9]-v[4])],colors[v.argmax()],f'{err(v):.5f}']for k,v in z])
put(f"例中联合 R=1−{err(z[3][1]):.5f}/{err(z[0][1]):.5f}={100*(1-err(z[3][1])/err(z[0][1])):.2f}%。改问苹果果肉时，单走六处的输出变化范数从 1.669 降到 0.143，改用选中时生成的同一增量则为 1.313。错配时灰色刚好超过绿色，白绿分差不足以判定赢家。反例为 Qwen 第 0 行，铜勺自然换玻璃桥后的目标是蓝，联合却给出绿。")
put("""### 结果及意义

三模型均用同一组物体。表内 R、投影、能量比、改善以百分数或百分点表示，方括号为按组重抽区间。先报告选中实验物时的预设判定，后列改问参照物的抑制对照。""")
table(['模型','单问异色行','净优势','8格过门','重算 D / I / 联合 R','自然六处配套 R','D / I / 联合过门'],[[n,g['all']['both']['n'],est(g['all']['both']['adv']),sum(g[str(k)]['pass']for k in range(8)),seq([s['on']['effect'][k]['R']for k in ('direct','indirect','joint')]),est(s['on']['effect']['naturalPair']['R']),' / '.join(str(s['on']['verdict'][k])for k in ('D','I','joint'))]for n,g,s in zip(names,gates,allst)])
table(['模型','联合 R','加回 I','加回 D','比等幅错配','比加法','J能量','单D/单I/联合/自然翻转'],[[n,est(v['effect']['joint']['R']),*[est(v['test'][k])for k in ('addI','addD','right','jointVsSum','interaction')],' / '.join(str(v['effect'][k]['hit'])for k in ('direct','indirect','joint'))+' / '+str(v['switch'])] for n,v in zip(names,[s['on']for s in allst])])
table(['模型','K / V 单换 R','B0 / B8 / B14 起算 R','B0比B8','B8比B14','I 相对自然六处作用恢复','加回I/D正收益组数'],[[n,seq([v['effect'][k]['R']for k in ('key','value')]),seq([v['effect'][k]['R']for k in ('indirect','late8','late14')]),*[est(v['test'][k])for k in ('early','mid','IvsNatural')],str(dt['on']['direct_robust']['positive'])+' / '+str(dt['on']['indirect_robust']['positive'])] for n,v,dt in zip(names,[s['on']for s in allst],details)])
put("跨层记录每层六处生成增量 ΔV 和自然换名增量 V* 的范数平方及内积。对 B14 至末块求和得六处 V 的 R。再单独计算未选中与选中时的能量比。生成能量和输出能量的空间不同，不能把二者的比解释成传输率。")
table(['模型','六处 V 恢复率','未选/选中 V','未选/选中 I','未选/选中 D','未选/选中联合','改问时联合 R'],[[n,est(t['from0']['read']['on']['recovery']),est(t['from0']['read']['ratio']),*[est(v['suppress'][k])for k in ('indirect','direct','joint')],est(v['off']['effect']['joint']['R'])]for n,t,v in zip(names,tr,allst)])
put("固定同一增量换接收者。分别取选中和旁物条件生成的逐层 ΔV，叠加到两种接收者自己的六处原始 V 上，保持 D 关闭。Eab=Σ‖Y−X‖²，a、b 对应生成端和接收端，1 为问实验物，0 为问旁物。接收倍率为 √((E10/E11)(E00/E01))，来源倍率为 √((E01/E11)(E00/E10))。乘积恒为 E00/E11，只作对数分解，不判定唯一机制。")
table(['模型','固定选中增量 E10/E11','固定旁物增量 E00/E01','接收倍率','来源倍率','接收端抑制通过'],[[n,est(s['suppress']['fixedOn']),est(s['suppress']['fixedOff']),est(d['receiver']),est(d['source']),s['suppress']['both']]for n,s,d in zip(names,allst,details)])
put("""**主判。** 选中实验物时，三模型的直接路径、间接增量及联合保真均通过。32 组逐组汇总的两项回补收益在三个模型均为正。间接路径有可辨识的来源特异性，等幅错组无法替代。改问旁物时联合恢复只有 28%–59% 左右，未达高保真。Llama 左右关系、说明句在后、实验物先提及的行为格未过，不单独认定该格有语义选择。写入端能量衰减三者均过。固定增量后，GLM 与 Llama 只在选中条件生成的增量上有显著接收端衰减，两种来源均稳定减弱的主张三者均未过。这个结果限于 I 路与实测幅度，直接读取 D 的抑制位置尚未分解。""")
put("事后另取自然 A、B 的颜色各与自己单问第一名一致且两者不同的行。每行只检验首选复现，未据此筛选主检。加入 p4703_qualified.py 复核。")
table(['模型','一致行 / 组数','仅 D','仅 I','联合','错配联合'],[[n,str(z['n'])+' / '+str(z['groups']),*[z['hits'][k]for k in ('direct','indirect','joint','wrongJoint')]]for n,z in zip(names,get('qualified'))])
put("""**解释与限制。** 同一物名变化对末四的直接作用，与六处生成的补充信号可分开操纵。在此材料内，联合效果强于把两条单路的输出变化相加。四格等价于在受控反事实下切断并恢复两个输入，未说明它们是唯一必要通道。生成差异从同一层输入影响注意力写入，首个可能改变的六处 V 在下一块。B0 起算最初一块后的高复现存在结构原因，初始输入除名词外全相同。B8、B14 晚起算仍用原模型先算好的物名缓存，不能由此否定更早的物名形成作用。只换物名 K 的效应检验换名造成的键差，未抹掉随选择词变化的 Q 或整段注意力归一化。
**下一步。** 优先分离生成端的选择和写入。在物名相同、仅改选择词的对照上，先将六处的 Q 与两段物名的 K、V 独立固定或重算，并保留非物名竞争项。在干预前从 hs8/14 预测逐层六处新增写入与未选/选中能量比，和固定倍率、词面及延迟起算比较。按未见物体和句式锁定测试，原面板只用于发现。若选择权重不足以预测增量，转查六处状态的残差继承和 Gate×Up 调制。未验跨名同一性、真实颜色容量、持久编辑和一般语言机制。""")
put("### 运行与复核")
for n,tag in zip(names,tags):
    root=R/tag[0];log=(root/'progress.log').read_text('utf8').strip().splitlines()
    put(f"- {n}  {log[-1]}，最大校验误差 {max(read(root/'audit.json')['errors'].values()):.7f}")
put("""本机 RTX 5080，模型与依赖版本见各 plan.json。实读 P4702 清单 73 项和 P4697 快照 49 项。先在 tests/gpt5/ 下以 p4703_panel.py 编排，协议、材料与运行代码见 seal.json。python -u tests/gpt5/p4703_run.py 触发串行三进程。第一次 Qwen 于 B0 独立回放时校验批 32 行取了 128 行旋转位置编码，未产出实验端点，保留 failed_q 原脚本、原锁和日志，按实际行数切片后重新封存并全量运行。汇总初次读等幅反指分支名称有误，统一为 otherCueNorm 后用原始分数复算，未改检查标准。每个模型运行 p4703_score.py、p4703_detail.py，另用 p4703_charts.py、p4703_case.py、p4703_report.py 出图和报告。python tests/gpt5/p4703_audit.py 重分词、核对输入、回放与旧分数，独立以 55 对颜色分差复算四格、方向、误差与抑制指标。只作本机复算，无独立节点复现。
结果目录 tests/gpt5/result/p4703/。q/g/l 内 arms.npz 存所有十一色端点与自然分数，trace.npz 按层和处理记录六处 V 差异能量、自然差异能量、内积、跨指向内积，保留原型与代码供全量重跑，未持久化全部状态张量。*_cases.jsonl 按行连到原句与供体，*_stats、*_trace、*_gates、*_detail 的 json 为分项及重抽区间。主协议 protocol.md 与补充 diagnostic.md 分开，最终哈希见 final.json。图见 case、layers、routes、source、suppress 的 PNG。""")
write(R/'conclusion.json',dict(phase=4703,models={tag:dict(primary=v['on']['verdict'],R=v['on']['effect']['joint']['R'],formation=t['from0']['read']['ratio'][2]<1,read=v['suppress']['both'])for tag,v,t in zip(tags,allst,tr)}))
(R/'README.md').write_text('\n'.join(lines),encoding='utf8')
