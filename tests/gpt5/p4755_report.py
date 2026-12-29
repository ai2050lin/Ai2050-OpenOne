"""Produce a linked local atlas without changing the client."""
from p4755_panel import *
def value(x):
    if x is None:return '无'
    if isinstance(x,list):return f'{x[0]:.6f} [{x[1]:.6f}, {x[2]:.6f}]'
    if isinstance(x,float):return f'{x:.6f}'
    return str(x)
def main():
    def files(s):return {k:read(R/(k+'_'+s+'.json'))for k in MODELS}
    a=files('score');g=files('layers');b=files('bridge');d=files('detail')
    joint=read(R/'joint.json');rel=read(R/'relations.json')
    out=dict(phase=4755,offline=True,models=list(MODELS),scores=a,roleGeometry=g,exploratory=b,detail=d,
        audit=read(R/'audit.json'),joint=joint,relations=rel,vectorCheck=files('paths'),fullArms=[ARMS[h]for h in FULL],arms=ARMS,
        limits=['32 paired topic groups','not open paraphrase grading','one English template family','no multiple comparison correction','no lasting edit'],
        distributionPass=[k for k in a if a[k]['tests']['sense']['passed']],glossPass=[k for k in a if a[k]['full']['passed']])
    t,u=[np.array([v['realVsIt'][m]for v in b.values()])for m in ['real','placeholder']]
    out['commonDirection']=[int(c.all(0).sum())for c in (t>0,u>0,t>u)]
    write(R/'conclusion.json',out)
    text=['# P4755　跨语序角色与并行路径','[实验记录](README.md) · [预注册](protocol.md) · [样本与答案](rows.json) · [逐行输出](case_results.jsonl) · [全部读数](conclusion.json)','![功能图谱](paths.png)']
    def section(title,desc,header):
        text.extend(['','## '+title,'',desc,'','| '+header+' |','|'+ '---|'*(1+header.count('|'))])
    def row(*v):text.append('| '+' | '.join(map(value,v))+' |')
    section('行为资格','每词两种完整候选，按每片平均对数概率。总和与平均各报一次。两种角色均胜才记双中。标准布局四题要求两个目标的两个角色逐题胜过另外三项。','模型与口径 | 单题 /1024 | 双中 /512 | 全布局 /64词 | 标准双中 /128 | it 双中 | 真独中 | it 独中 | 四题 /64')
    for k,s in a.items():
        for m in ['natural','sumNatural']:row(k+(' 均值'if m=='natural'else' 总和'),*[s[m][key]for key in ['wins','paired','allLayout','nBase','it','extra','reverse','allFour']])
    text.append('\n三模型标准布局交集 '+str(joint['natural']['qualified'])+'/128 真独中，'+str(joint['natural']['four'])+'/64 四题均胜。位置控制包括语气变化。')
    section('提示词对照','标准布局，同词同候选互换角色后正确分差均值为 r。三模型共同计数依次为 '+str(out['commonDirection'])+'，分母 128。it 是保留提示的占位对照，未控制所有词汇效应。','模型 | 真词 r 正 | it 的 r 正 | 真词 r 大于 it | 配对优势')
    for k,detail in b.items():
        eff=detail['realVsIt'];row(k,detail['positive'],eff['positive'],eff['stronger'],eff['ci'])
    section('跨语序方向','Δ 按主题身份固定正负，原始与去布局共同位移后的跨序余弦。换目标列比较同主题两词。偶分量指两序 Δ 均值的能量份额，奇分量等于 1 减偶分量。仅观察，分母为零记无。','模型 | 末位阶段 | 原始 | 跨序去均值 | 换目标 | 换内部间隔 | 换尾部间隔 | 偶分量')
    for k in a:
        for n,point in zip(['0','8','14','18','20','route','deep','end'],read(R/k/'audit.json')['points']):
            x=g[k]['states']['last'+n];u=d[k]['stages'][str(point)]['end']
            row(k,'hs'+str(point),*[x[i]for i in ['raw','order','object','inner','tail']],u and u['even'])
        for i in range(5):
            x=g[k]['states']['product'+str(i)];row(k,'乘积 '+ARMS[i],*[x[t]for t in ['raw','order','object','inner','tail']],d[k]['stages'][ARMS[i]]['even'])
    section('路由与位置','末位注意力份额按头均值。有效减排除与后位减前位由平衡材料分别估计。','模型 | 组 | 物名 | 有效主题 | 排除主题 | 有效减排除 | 后位减前位')
    for k in a:
        for key,h in g[k]['heads'].items():row(k,key,*[h[x]for x in ['name','use','ignore','role','late']])
    section('因果干预','全词表 KL 以原样为基准，越低越好。末三列仅标准布局，越高越好。— 表示没有重新计算整句。','干预 | 词义 KL /1024 | 四属性 KL /512 | 质地 KL /128 | 正确分差 | 正确 /256 | 双中 /128')
    for k,s in a.items():
        for i,t in enumerate(ARMS):
            tail=[s['full']['avg'][FULL.index(i)],s['full']['wins'][FULL.index(i)],d[k]['arms'][t]['paired']]if i in FULL else ['—']*3
            row(k+' '+t,*[s['tests'][m]['kl'][i]for m in ['sense','attr','texture']],*tail)
    section('预注册对照','词义 KL 的差为对照减预测，正数有利。钳制差为钳自然减 AB，正数提示补偿。分差损失为自然减干预，交互为联合损失减单项之和。分差救援为预测减受损或错位。区间按 32 主题重采 2000 次，未作多重校正。','模型 | 端点 | 比较 | 均值与 95% 区间')
    for k,s in a.items():
        for m in ['sense','attr']:
            for key,v in s['tests'][m]['gap'].items():row(k,m+' KL',key,v)
        for key,v in s['full']['gap'].items():row(k,'完整释义',key,v)
    section('跨模型类别关系','旧 32 类四属性，跨物体估计类别关系，控制字符、长度与类节点。496 条边有依赖，仅作描述。','阶段 | Qwen–GLM | Qwen–Llama | GLM–Llama')
    for key,v in rel.items():
        if v['adjust']:row(key,*v['adjust'])
    section('路径方向复查','事后诊断，以 109 个候选首片的去均值 logit 计算。e 为钳制后相对原样的偏移，v 为解除该钳制的改变量，保留另一分支的动态计算。反向只要求内积负，改善还要求 −2〈e,v〉大于 ‖v‖²。','模型 | 解除钳制 | 反向 /1024 | 改善 /1024 | 误差平方减少 | 正确首片分差增量')
    for k,c in out['vectorCheck'].items():
        for name,x in [('attWithMLP','attRole'),('mlpWithAtt','mlpRole')]:
            v=c[name];row(k,name,v['opposed'],v['improved'],v['saved'],c[x])
    section('附加诊断','每对正确分差为 m₀、m₁。令 r=(m₀+m₁)/2，b=(m₀−m₁)/2，双中当且仅当 r>|b|。这里的 b 包括候选长度与措辞偏好。联合预测减 AB 的分差变化分到首片与其余词片。','模型 | r 正 /128 | 正但不足 | 平均 r | 平均绝对 b | 首片贡献 | 余片贡献')
    for k,t in b.items():row(k,t['positive'],t['insufficient'],t['signal'],t['absoluteBias'],t['byArm']['joint256']['first'],t['byArm']['joint256']['rest'])
    (R/'atlas.md').write_text('\n'.join(text)+'\n','utf8')
    print(out['distributionPass'],out['glossPass'])
if __name__=='__main__':main()
