from p4701_panel import *
tags=list(MODELS)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def get(k):return [read(R/f'{tag}_{k}.json')for tag in tags]
stats=get('stats');allst=[v['all']for v in stats];gain=get('gain');diag=get('diag');roles=get('roles');trace=get('trace');priorg=get('old_gain')
lines=[]
def put(s=''):lines.append(s.strip()+'\n')
def table(head,rows):
    put('| '+' | '.join(head)+' |\n|'+'---|'*len(head)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |'for row in rows))
def pct(v):return f'{v*100:.2f}'
def est(v):return pct(v[0])+' ['+', '.join(map(pct,v[1:]))+']'if v else '未定义'
def seq(t):return ' / '.join(pct(v[0])for v in t)
q=read(R/'qwen.json');a=dict(np.load(R/'q/arms.npz'))
i=128;j=64
put("""### 测试目标

P4701 在 P4700 之后检验两个可以分别失败的命题。第一，问法改变后，换物名 V 引起的十一色分数变化能否用一个接收者共享倍率表示。第二，前文指向不同对象后，相同问尾的六个位置能否通过 K 或 V 把差异传给最后四处。检验替代解释包括选择词表面、先后序号、共同起点及颜色先验。仅做本地测试，依用户指令跳过中心，不更新客户端 3D 图谱。

### 测试输入文本

本轮自制 40 组，每组四个实验物名和一个固定参照名。组合词完整名称在所查 P4692–98、P4700 面板中剔重，组内五个名字在三分词器均各两片且互不共享。组间仍可共用单词。所选英文名与搭配不保证真实世界中有唯一颜色。每模型 200 个单问校准，4×40×16=2,560 个双物问句。登记 f=8r+4o+2a+c，r 为左右或大小，o 为实验物先或后，a 为它的标签，c 为选择标签，a=c 时选择实验物。分别填入 “On the {side} is the {name}.” 或 “The {size} object is the {name}.” 两句，拼接 “Focus on the {cue} object. What color is it? The answer:”。例为 Qwen 第 2 组首物 peach seed，参照 suede bag。事后用它展示一次成功和一次失败，行号从零开始。""")
for label,b in [('原句',0),('换指向',4),('换标签同选择词',8),('改序仍选桃核',16),('改关系仍选桃核',32)]:put(f"- {label}（{i^b}） {q['rows'][i^b]['text']}")
put('单问 '+q['cal'][10]['text']+' / '+q['cal'][14]['text']+'。多供体依次替换为 raspberry jam、cow ear、wooden plate。')
put("""### 修改方案

三模型串行，本地 CUDA 逐块取冻结 BF16 权重以 FP32 SDPA 计算，不改权重。块号、行号和词位从 0 开始，hs[k] 为 Bk 入口。Qwen 原例实验物名在 [5,7)，另一物在 [13,15)，选择词在 18，六处 [19,25) 为 object / . / What / color / is / it，末四 [25,29) 为 ? / The / answer / :。GLM、Llama 各位置依次加 2、1。同模型全部双物行末十词元相同。固定末四 hs[14]，从 B14 到末块（39、39、31），逐层只改末四可读取的六处缓存，可独换旋转后 K、V 或同换，末四自身逐层重算。其余前缀使用原句自然缓存，六处之间不受此干预再计算。供体臂独立替换两片物名 V，物体提及位置随语序走。六处对照每组前两物 1,280 行 × 13 臂，三供体全量 2,560×3 臂。双恢复回放原缓存，仅校验实现。

### 对照与判定标准

主协议 protocol.md 先封存。单问首选异色时，分别选择两方，指定对象首选复现率减误选率的区间下界均正；另列单问第一二名分差相差≤1 的匹配集。40 组为独立重抽单位，4,000 次百分位 95% 区间，未校正多重比较，跨组三供体比例基线在重抽前拟合固定。主表均以全样本算，未按答对挑选。p 为沿自然换指向的投影，R 为相对原状态的平方误差下降率。联合 R≥80% 且下限正才算高保真迁移。分支的 p 差与中点救援 R 差须同向且区间排除零。跨布局、语序、关系的换物减同物投影差须下限正。共享增益 R≥80% 且胜过零、原样和其他组固定比例三项，改善区间下限全正。去共同起点、旧标量及误差分解为旧数据开封后、新结果产生前追加的诊断。自然分数的顺序分解为事后探索。

### 计算过程

最后一个冒号经末归一化和反嵌入后，每色汇总对应词元的 logsumexp，共 48 个候选词元。下表是 Qwen 第 128 行的原始颜色分，单问桃核白、麂皮包棕，第一列仅表示十一色内胜出。""")
vals=[('原句',a['base'][i]),('自然指右',a['base'][i^4])]+[(k,a[k][j])for k in ['K','V','KV','neutral','restoreK','restoreV','layout','role','order','ordinal','relation','cross']]
table(['条件','首选','白','棕','白减棕'],[[k,colors[v.argmax()],*[f'{s:.5f}'for s in (v[9],v[2],v[9]-v[2])]]for k,v in vals])
put("""对每个十一色向量减其色均值，原句为 X，自然反指为 T，干预为 U。p=Σ⟨U−X,T−X⟩/Σ‖T−X‖²，R=1−Σ‖U−T‖²/Σ‖T−X‖²。中点臂 N 对每层每处 K、V 取两句平均，分别回补原始 K 或 V，救援 R=1−Σ‖回补−X‖²/Σ‖N−X‖²。K、V 联合交互为 pKV−pK−pV。投影为负或救援为负都允许。""")
x=center(a['base'][i].astype(float));t=center(a['base'][i^4].astype(float));u=center(a['V'][j].astype(float))
den=(t-x)@(t-x)
put(f"例中只换 V 的 p={(u-x)@(t-x):.4f}/{den:.4f}={(u-x)@(t-x)/den:.4f}，R=1−{(u-t)@(u-t):.4f}/{den:.4f}={1-(u-t)@(u-t)/den:.4f}。即使保留桃核这个目标，倒序的六处缓存移入原句后首选为红。")
d=np.load(R/'qwen_gain.npz');effect=d['effects']
v=effect[2,0,0];w=effect[2,1,0]
num=(v[:2]*w[:2]).sum();den=(v[:2]**2).sum()
put(f"""多供体预报单独计。D=居中(换物名 V 后−自然)。取实验物被选中时的 D 为来源 x，改变问法后的为 y。留出第三条，倍率 g=Σ前两条⟨x,y⟩/Σ前两条‖x‖²。桃核由左转右，以覆盆子酱和牛耳校准，g={num:.6f}/{den:.6f}={num/den:.5f}，木盘方向的白减棕增量由 {v[2,9]-v[2,2]:.5f} 预测为 {(v[2,9]-v[2,2])*num/den:.5f}，真实 {w[2,9]-w[2,2]:.5f}。每个供体轮换留出，40×8×4×3=3,840 条/转换/模型，共享同组材料。R=1−Σ‖y−gx‖²/Σ‖y‖²。使用来源三条和目的两条干预结果，仅检验条件补全。""")
put("### 结果及意义")
put("表中小数为百分数或百分点，方括号为 95% 区间。英文文件标识与原始产物一致。")
table(['模型','单问首选异色行','命中/误选','净优势','匹配行','匹配净优势','四格行为全过'],[[n,v['gate']['all']['n'],str(v['gate']['all']['hit'])+'/'+str(v['gate']['all']['miss']),est(v['gate']['all']['advantage']),v['gate']['matched']['n'],est(v['gate']['matched']['advantage']),all(s[str(k)]['gate']['pass'] for k in range(4))]for n,v,s in zip(names,allst,stats)])
table(['模型','pK','pV','pKV','R 单V / 联合','恢复K','恢复V','主导','联合过门','换V / 联合命中 / 自然翻转'],[
 [n,*[est(s['p'][k])for k in ['K','V','KV']],seq([s['R'][k]for k in ('V','KV')]),est(s['rescue']['restoreK']),est(s['rescue']['restoreV']),s['stronger'],s['KVpass'],f"{s['hit']['V']}/{s['hit']['KV']}/{s['switches']}"]for n,s in zip(names,allst)])
table(['模型','pK−pV','救援 K−V','交互','中点能量比','去共同偏移 pV / pKV'],[[n,*[est(s['delta'][k])for k in ('KminusV','recoverKminusV','interaction')],est(s['neutralPower']),seq([s['residual'][k]for k in ('V','KV')])] for n,s in zip(names,allst)])
put("下表每格两物均衡。换标签组只换布局会换物，同时换布局和选择词保持同物。倒序组倒序并换指向会换物而保持所指序号，仅倒序则同物换序号。换关系组在左右与大小之间转换，再交叉换指向。分别取两种六处缓存移植的 p 差，正数倾向物体，负数倾向对应替代线索。")
table(['模型','关系/实验物顺序','pK / V / KV','主导','换标签差','倒序差','换关系差'],[
 [n,label,seq([s[k]['p'][m]for m in ('K','V','KV')]),s[k]['stronger'],*[est(s[k]['delta'][m])for m in ('layout','order','relation')]]
 for n,s in zip(names,stats)for k,label in zip(('all','0','1','2','3'),('合并','左右先','左右后','大小先','大小后'))])
put("自然输出的补充分解。每个物体和关系下，用 o、a 的 ±1 编码，对自然切换选择词得到的四条十一色向量分别按 1、a、oa、o 加权平均。四个正交对比分别对应选择词、所指物、提及序号和顺序对选择词的调制，平方和等于四条向量平均平方能量。隐状态另算固定顺序、同关系四格中布局×选择词能量占比，包含提及序号影响。hs[0] 同词元全同，零分母留空。")
table(['模型','自然输出 物体 / 序号 / 选择词 / 其他','六处 hs4 / 8 / 14 / 20 / 26 / 末块入口','冒号同层'],[
 [n,seq([r['all'][k]for k in ('object','ordinal','cue','cueOrder')]),*[seq([v[b+str(l)]['total']for l in (4,8,14,20,26,describe(tag)['blocks']-1)])for b in ('six','last')]]
 for n,r,v,tag in zip(names,roles,trace,tags)])
put("旧 37 组复算和新 40 组分开。下表比例相对零预测，跨组倍率按同一来源条件从其他组计算。原样预测直接用 x，切换目标时其误差可远大于零基线。去共同基准只用两供体彼此差向量估倍率。")
table(['模型','P4700 换措辞 / 同目标双换 / 反指','旧倍率直接测新反指','新反指转向损失 / 倍率损失'],[[n,seq([o[k]['two']['R']for k in ('wording','same','focus')]),est(d['focus']['fixedOld']),seq([d['focus'][k]for k in ('directionLoss','amplitudeLoss')])] for n,o,d in zip(names,priorg,diag)])
table(['模型','变换','两供体 R','跨组 R','优于跨组','去共同基准 R','逐边最优上限','55 分差同向','通过'],[
 [n,label,est(s[k]['two']['R']),pct(s[k]['pool']['R'][0]),est(s[k]['advantage']['pool']),est(d[k]['cancel']),pct(s[k]['oracleR']),pct(s[k]['two']['sign']),s[k]['pass']]
 for n,s,d in zip(names,gain,diag)for k,label in zip(('same','order','relation','focus'),('改标签同物','倒序同物','换关系同物','反指'))])
put("反指时，令 g*=⟨x,y⟩/‖x‖²。预测误差平方精确分为 ‖y−g*x‖² 与 (g−g*)²‖x‖²，前者无法靠调整倍率消除。逐边最优使用真实目的数据作诊断上限。")
put("反指的目的端信号很小，不能把转向损失解读成总输出大幅改变。另做事后筛选，两次自然胜色必须各自与单问一致且异色，双向重复计数，不当作独立样本。")
rows=[]
for tag,n,s in zip(tags,names,gain):
    arr=dict(np.load(R/tag[0]/'arms.npz'));ix=arr['rec']
    u=arr['cal'][ix//64*5+ix%4].argmax(1);v=arr['cal'][ix//64*5+4].argmax(1)
    w=np.where(np.isin(ix//4%4,[0,3]),u,v);b=arr['base'].argmax(1)
    mask=(u!=v)&(b[ix]==w)&(b[ix^4]==np.where(w==u,v,u))
    rows.append([n,pct(s['focus']['energyRatio']),pct(s['focus']['g'][1]),int(mask.sum()),len(np.unique(ix[mask]//64)),*[int((arr[k].argmax(1)[mask]==b[ix^4][mask]).sum())for k in ('K','V','KV')]])
table(['模型','反指/原始能量 %','倍率中位数 %','一致行','组数','K 命中','V 命中','联合命中'],rows)
put("""**判决与边界。** 同样的 object 到 it，初始向量相同，换指向后六处的 V 已携带足以让接收端改变颜色偏好的内容。三模型四格均由 V 主导。K 单换效应小，K 与 V 的联合交互在 Qwen、GLM 为正，在 Llama 为负。这里的 K 只是后四处读取这六个位置时使用的键，不能排除更早的 QK 选择、物名重读、残差和门控。中点消融也只消去两句在这条路径上的对比，末四自身仍保留原始信息。六处是联合干预，不能给单个词元排因果名次。
自然输出变化约 91%–94% 随所指物体，选词与提及序号单独不足以解释。反直觉之处在于自然回答很跟物体，缓存却未必能跨顺序搬用。GLM 倒序差合并跨零，左右为负、大小为正。两模板的句首结构和标签含义不同，颠倒物体也改变相对距离。跟随物名仍可能利用词形或先验，未确认跨名身份。上述强恢复率是对真实模型分数的保真，不能当作真实颜色准确率。
保留目标时三类变化的二供体倍率均过门，但对其他组固定倍率的优势仅约 0.5–3.0 个百分点。目标切走后，Qwen、GLM 即使逐边事后选择最优标量也无法达到 80%，仅 Llama 按原方案通过。消去两条校准方向的共同自然起点后，Qwen 反指比固定倍率多 0.67 点，区间跨零。三者反指后只保留约 0.82%–5.57% 原作用能量。支持指向条件下的强弱变化与剩余方向变化共存，未识别通用标量门。旧面板上拟合的单一倍率远低于本次局部校准，不能据此声称已从词嵌入直接预测。
**理论与下一步。** 候选为 D新=gD原+u，u 为不能沿原方向解释的剩余。正交分解是恒等式，其可检验内容在于能否用早期信息预报 g 与 u。下一步优先在同句法框架中轮换指代标签、物名次序与填充距离，保持末十词元和测量位置一致，交叉交换前文物名缓存与六处 V，看倒序失败能否由恢复配套的上游状态救回。旧组只训练新组锁定，入模只许 hs[8]/hs[14] 和来源效应，与按模板固定倍率、零变化及词面距离基线比较。若倒序差仍反转，限制为模板相关的联合读取。低能量残差须同时过绝对误差和有符号分差检验；不继续只调倍率。对百万容量、精确改色和一般语言能力仍无验收结论。""")
put("### 运行与复核")
for n,tag in zip(names,tags):
    root=R/tag[0];log=(root/'progress.log').read_text('utf8').strip().splitlines()
    put(f"- {n}  {log[-1]}，校验最大误差 {max(read(root/'audit.json')['errors'].values()):.7f}")
put("""本地 .venv，RTX 5080，版本见各模型 plan.json。核对 P4700 原清单 92 件、P4697 快照 49 项。Qwen 首次在 B14 回放校验时以全批 slots 索引子集导致维度不符，未产出端点。改为 slots[rec] 后重新封存运行，失败日志和对应旧封存留 failed_q/。GLM 分析第一次早于结果落盘，等 done.json 后重做。旧诊断锁 old_gain_lock.json 早于新输出。主协议及输入、运行代码见 seal.json，分析代码为事后封存，未把统计复算当新样本。预设 3 小时预算内。在线登记、上传和独立节点复现均未进行。
脚本目录 tests/gpt5/，顺序为 p4701_panel.py 制表，p4701_gain.py old 复算，python -u tests/gpt5/p4701_run.py 串行三模型，p4701_diagnostic.py freeze 在首个新端点前固定旧倍率。其后 p4701_gain、score、diagnostic、roles 按 qwen / glm / llama 运行，charts、report 出图和报告。只读复核用 python tests/gpt5/p4701_audit.py，重分词、逐组对齐、回放并从 55 分差另算主要投影、救援和三供体预测。仅在同台机器独立算术复算。
结果入口 tests/gpt5/result/p4701/。q/g/l 的 arms.npz 含 base、cal、donors、rec 和 13 臂原分，trace.npz 保存六处逐位置和末位的能量分子分母，未持久化完整原生场，无法从摘要恢复任意新干预。各模型 json 含文本和词元，*_cases.jsonl 按模型分片，行号连接输入。*_gain.npz 含每条测量与预测，*_gain、*_diag、*_trace、*_roles、*_stats 的 json 为统计和反例。branches、controls、gain、roles、trace 五张 png 图，最终哈希清单 final.json。""")
write(R/'conclusion.json',dict(phase=4701,local=True,models={tag:dict(branch=s['stronger'],joint=s['KVpass'],gain={k:v['pass']for k,v in g.items()},order=s['delta']['order'],orderCells=[st[str(k)]['delta']['order']for k in range(4)])for tag,s,g,st in zip(tags,allst,gain,stats)}))
(R/'README.md').write_text('\n'.join(lines),encoding='utf8')
