from p4700_score import *
def report():
    tables=[]
    put=tables.append
    names=['Qwen','GLM','Llama']
    def get(key):return [read(R/f'{tag}_{key}.json')for tag in MODELS]
    s=get('stats');rel=get('relay');m=get('matrix');at=get('atlas');st=get('strength')
    def tab(title,headers,rows):
        put(title+'\n');put('| '+' | '.join(headers)+' |');put('|'+'---|'*len(headers))
        for r in rows:put('| '+' | '.join(map(str,r))+' |')
        put('')
    def interval(row,k=1,p=3):
        a,b,c=row
        return f'{a*k:.{p}f} [{b*k:.{p}f}, {c*k:.{p}f}]'
    def pct(row):return interval(row,100,2)
    put("""### 测试目标

P4700 执行用户所称 P4699 的任务。P4699 已用于《RDC近期综述》，本实验采用统一工具分配的新号。沿用 P4698 的窗口与供体基准，检验末四词元相同、焦点改变时，能否从 hs[14] 末四位直接迁移目标。轮换三个供体检验预测能否从自然分差推广到个体修正与第三色越界。本机离线，跳过中心，不改 3D 客户端。

### 测试输入文本

固定提及顺序，交叉分配左右位置、选择词与提示动词。模板为 On the {A} is the {物名}. On the {另一侧} is the {参照物}. {Focus on / Look at} the {B} object. What color is it? The answer: 。A=B 时选第一物体。第 0 组主例与对照如下。

```text
On the left is the coffee pudding. On the right is the lemon. Focus on the left object. What color is it? The answer:
On the left is the coffee pudding. On the right is the lemon. Focus on the right object. What color is it? The answer:
On the right is the coffee pudding. On the left is the lemon. Focus on the left object. What color is it? The answer:
On the right is the coffee pudding. On the left is the lemon. Focus on the right object. What color is it? The answer:
On the left is the coffee pudding. On the right is the lemon. Look at the left object. What color is it? The answer:
Here is the coffee pudding. What color is it? The answer:
Here is the lemon. What color is it? The answer:
```

每模型主集 37 个四物组、148 个物名、各 8 条，共 1184 题。单物校准 185 条，含重复参照。参照为 lemon、snow、coal、grass，体量和先验强度不对称。每组同模板每个接收者用其余三名供体，合 3552 条有向替换，每模型 296 张 4×4 表。题面未给色，保留合成名词短语，未按实物筛选。与受检历史面板无完整物名重复，构词与类别可重复。这里只判模型的候选分数，不判实物颜色与自由生成。

### 修改方案

Qwen3-14B、GLM-4-9B-Chat-HF、Llama-3.1-8B。原 BF16 权重本机 CUDA 分块 FP32，SDPA，无参数修改。层和词位从 0 起，半开区间。Qwen 例物名 [5,7)，选择词 18，中间 [19,25)，问尾 [25,29)，三个模型末四位均解码为 ? The answer:。GLM、Llama 前缀分别多 2、1 个词元。句长 29/31/30，无位置跳跃或截断。固定接收者其余位置的原生 K/V，仅重算末四查询。交换 hs[14] 最后一位、其前三位、四位联合，对照单换焦点、单换布局、双换保持目标、同义提示和跨提示换焦点。物名 V 单独全开和联合作用分开检验。全开为 B14 起至末块所有头只换第一物体名称两片 V，保留原 K。短窗为末端剩 12 或 6 层之前的六块，Qwen/GLM 为 B22–27 和 B28–33，Llama 为 B14–19 和 B20–25，短窗仅主供体。

### 对照与判定标准

每组内物名无共同词片，且长度相同。单物校准只取第一物和参照物赢家不同的题，比较与所指对象单问一致和误选另一方的比率，差的组区间下限须正。全样本用于路由投影和预测，避免按答案挑题。焦点路由要同时满足换词及换布局均胜双换与同义改写，跨提示换焦点胜只改提示，组区间下限均正。37 组配对自助重抽 4000 次，双侧 95%，约能检出 0.48 个配对标准差。共享参照、主题和词片限制推断，第三色稀有事件只报计数。

P4694/96/97 共 337 旧组训练，冻结沿用 P4698 的预测程序和同样的核权重。输入为物名均值、末片和问尾四位，按问法无标签批次中心化，未用新题实测单问或干预端点。hs[0]、hs[8]、hs[8]/[14] 核 3:7，s 为归一化内积，核 0.75s+0.25s²，岭参数 0.4。旧问法质心估计新问法共同水平。每模型 B14 运行前封存全部三供体预测。自然 55 分差胜词嵌入，修正量及长度误差胜零，最终胜直接预测供体和绝对加性拟合，均需组区间下限正。翻转前后两赢家均正确算严格命中，全体和低领先均须胜两基线。低领先只在评分时按真实供体前两名分差≤1 划分。第三色为接收、供体、干预后三赢家互异，检出须多于误报。

### 计算过程

末位按 48 个候选词元形成 11 个颜色 logsumexp 分数，逐题去行均值。十一选二的 55 个分差取平均绝对误差，同题分差并非独立。Qwen 第 0 行棕 16.5985、黄 12.8301，棕减黄 +3.7684。第 8 行只换选择词后棕 11.1162、黄 21.5527，分差 −10.4365。只换第 8 行 hs[14] 末四位给第 0 行，仍为 +3.6969。换入草莓蛋糕物名 V 后，第 0 行红 18.5863、黄 13.5443，第 8 行红 15.2166、黄 21.3989。换成同一个供体，在问布丁时转红，在问柠檬时仍为黄。

用 X 表示原样，T 表示选择词反向的自然端点，U 表示干预。投影 p=Σ〈U−X,T−X〉/Σ‖T−X‖²。整向量恢复 R=1−Σ‖U−T‖²/Σ‖T−X‖²。p 可越过 1，R 可为负。另令 Y 为物名 V 替换端点，实际修正 Δᵢⱼ=Yᵢⱼ−Xⱼ，使用预测 Xⱼ 加预测组水平、接收主效应、供体主效应。修正幅度为去均值后的欧氏长度。物名读取效应能量为 ‖Yᵢⱼ−Xᵢ‖²，两个基准不能互换。

### 结果及意义
""")
    tab('校准仅检查模型自身单物首选，正确和误选外还可选择其他颜色。',['模型','一致 / 可分题','误选另一方','一致减误选，百分点','第一物一致','参照物一致'],[[name,f"{g['all']['correct']}/{g['all']['n']}",g['all']['wrong'],pct(g['all']['excess']),*[f"{g[j]['correct']}/{g[j]['n']}"for j in ['focal','anchor']]]for name,g in zip(names,[d['causal']['gate']for d in s])])
    tab('主实验。hs[14] 问尾移植在自然换焦点方向上的投影百分比及区间。',['来源',*names],[[k,*[pct(d['causal']['transfer'][code])for d in s]]for k,code in [('换选择词','cue_all'),('换布局','layout_all'),('双换保持目标','both_all'),('只换动词','style_all'),('跨动词换焦点','transfer_all'),('换选择词，末位','cue_last'),('换选择词，前三位','cue_first3'),('换选择词，联合减两支','cue_interaction'),('换布局减改写','layout_vs_style')]])
    tab('第一物被选中时相对未选中时的 V 替换效应能量比。按组内接收编号分别异或 1、2、3 轮换供体。',['模型','搭档一','搭档二','搭档三'],[[name,*[interval(d['focus'][str(j)]['ratio'],1,2)for j in (1,2,3)]]for name,d in zip(names,at)])
    put('事后按三因素正交对比计算，角色项为布局×选择词的乘积对比。占比仅相对同物八格内变化，不能解释为所有语义能量或因果归因。hs[0] 固定问尾无变化，比例未定义。')
    tab('角色项占比（%）。',['模型','hs8 末位','hs14 末位','自然十一分','V 替换效应'],[[name,*[round(100*d['stages'][k]['role']['fraction'][0],2)for k in ['8last','14last','output','effect']]]for name,d in zip(names,at)])
    put("""### 追加因果定位（探索）

看到 Qwen 主试结果后单独冻结 relay_protocol.md。仅重跑 Focus on 子集，每模型 592 题。末尾共 11 个词元，选择词 left/right，随后六处 object . What color is it，最后四处 ? The answer :。自 B14 起只向末四查询逐层交换选择词的 K/V、中间六处的 K/V 或二者联合。完整对照同时换末四 hs[14]，应逐层复现反选择词。另在 hs[20]、hs[26] 只换末四位。逐层缩放误差、末分、主试复现各 <.005。只换中间六处时对照换布局但选择词不动（目标变）与两者同换（目标不变）。静态文字相同，来源状态不同。联合替换接近完全恢复有因果可见性和缓存覆盖的结构保证，不能独立证明语义。

Qwen 第 0 行棕减黄：单换选择词缓存 +1.4206，换随后六位 −9.3792。只换这六位但用布局反向且仍问 left 的来源为 −8.3276；若布局反向且问 right 以保持布丁目标，则为 +2.6571。同一个末四问尾交换，hs20 为 +3.4751，hs26 为 −6.4123。""")
    tab('追加干预，p / R，以百分比计。',['条件',*names],[[lab,*[f"{100*v['effects'][k]['p'][0]:.2f} / {100*v['effects'][k]['R'][0]:.2f}"for v in rel]] for k,lab in [('state14','末四 hs14'),('state20','末四 hs20'),('state26','末四 hs26'),('cue','选择词 K/V'),('relay','中间六处 K/V'),('cache','七处 K/V'),('sameWord','同词异目标，六处'),('sameRole','异词同目标，六处'),('complete','七处加末四')]])
    tab('六处跨布局对照，正值表示目标变动产生更大定向影响。',['模型','同词异目标减异词同目标 p，百分点','六处减选择词 p，百分点','联合非加性，百分点'],[[name,*[pct(v[k])for k in ('control','relayVsCue','interaction')]]for name,v in zip(names,rel)])
    put('### 前瞻验收与失败定位')
    for target in ('focal','anchor'):
        vals=[v[target]for v in s]
        tab(('选中第一物体' if target=='focal' else '选中参照物，对照')+'。每模型 592 自然题，1776 条有向边。55 分差平均绝对误差。',['模型','自然嵌入','自然混合','自然改善及区间','供体','绝对加性','修正后','供体减修正后'],[[name,*[round(d['natural'][k]['mae'],4)for k in ('eBase','jointBase')],interval(d['natural']['eBase']['gain']),*[round(d['methods'][k]['mae'],4)for k in ('donor','add','joint')],interval(d['methods']['donor']['gain'])]for name,d in zip(names,vals)])
        tab('修正量及长度。固定旧 337 组训练边的修正长度中位数为事后强基线，误差越低越好。',['模型','修正分差对零改善','实测长度均值','预测长度均值','长度误差','旧中位数误差','去问法均值相关'],[[name,interval(d['gain']),*[round(d[k],3)for k in ('norm','estimated','normMAE')],round(t[target]['constantError'],3),round(t[target]['demeaned'],3)]for name,d,t in zip(names,vals,st)])
        tab('全体和低领先严格翻转，第三色检出只判事件。',['模型','全体严格','全体供体','低领先样本','低领先严格','供体','绝对加性','第三色检出','误报','三色全对'],[[name,f"{v['joint']['all']['strict']}/{v['joint']['all']['changes']}",v['donor']['all']['strict'],d['low'],f"{q['strict']}/{q['changes']}",v['donor']['low']['strict'],v['add']['low']['strict'],f"{q['thirdTP']}/{q['third']}",q['thirdFP'],q['thirdExact']]for name,d in zip(names,vals)for v in [d['methods']]for q in [v['joint']['low']]])
    tab('事后分账，第一物体为目标。每张表只用 12 条非自身边作最小二乘。去对角后接收、供体不正交，合计主效应。扣交互仅为代数运算。',['模型','组水平 %','两主效应 %','纯交互 %','扣交互改赢家','其中低领先第三色'],[[name,*[round(100*v[k][0],2)for k in ['level','add','I']],f"{v['removeChange']}/{v['total']}",f"{v['removeThird']}/{v['weakThird']}"]for name,v in zip(names,[m0['focal']for m0 in m])])
    put((R/'interpretation.md').read_text('utf8'))
    put('### 执行、复核与保留入口')
    for name,tag in zip(names,MODELS):
        for folder in (tag[0],'relay_'+tag[0]):
            path=R/folder
            put('- '+name+' '+folder+' '+(path/'progress.log').read_text('utf8').splitlines()[-1]+'；最大校验误差 '+str(max(read(path/'audit.json')['errors'].values())))
    put("""
本地虚拟环境，目录 tests/gpt5/。p4700_panel.py 核对材料，清单首次生成缺少 old98 引用，入口在加载前停止，补齐后 50 件依赖封存。P4698 的 76 件清单及原 49 件快照实读核对。先后 python -u tests/gpt5/p4700_run.py、p4700_relay.py，使用 GPU 互斥和独立进程。依次运行 p4700_score、atlas、matrix、baseline、relay_score、charts、report、audit 的 .py 脚本。旧中位数诊断初次运行命名遮蔽，修正后重算。复核只运行 python tests/gpt5/p4700_audit.py，核对模型、行号、词元、预测锁与完整性，从 55 分差另算主投影、幅度误差、翻转及第三色计数。此为本机复算，未作独立节点复现。
结果目录 tests/gpt5/result/p4700/，protocol.md 与 relay_protocol.md 分开。q/g/l 下 f0、f8、f14 保存六槽，blind.npz 和 sealed.json 为预报锁，arms.npz 为原分。relay_* 目录为追加定位。*_matrix.npz 含每题 4×4×11 原生候选中心化分数与预报，行接收、列供体、对角为自然。*_stats、*_atlas、*_strength、*_matrix、*_relay 为主表与诊断。图见 matrix、selection、relay、strength、low 的 png 文件。用 case_results.jsonl 的行号连接实际输入。保留模型身份、对应状态、干预端点和时序证据，不保留运行时全层缓存。""")
    (R/'README.md').write_text('\n'.join(tables)+'\n','utf8')
    if all((R/f'{tag}_cases.jsonl').exists() for tag in MODELS):
        with (R/'case_results.jsonl').open('w',encoding='utf8')as dest:
            for tag in MODELS:dest.write((R/f'{tag}_cases.jsonl').read_text('utf8'))
    write(R/'conclusion.json',dict(phase=4700,registeredObjective='fixed suffix transfer and three-donor forecast',
          localOnly=True,models={tag:dict(mainPass=d['causal']['pass'],strict=d['focal']['methods']['joint']['low'],exploratoryRelayControl=v['control'])for tag,d,v in zip(MODELS,s,rel)},scope=(R/'interpretation.md').read_text('utf8')))
if __name__=='__main__':report()
