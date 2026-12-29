"""Regenerate numerical appendix in each panel's native units."""
from p4715_score import *
def table(tag):
    def readout(k):return read(R/f'{tag}_{k}.json')
    z=readout('score');l=readout('local');b=readout('behavior')['test'];e=readout('funnel')
    d=z['dose'];r=z['rescue'];p=z['prediction'];s=z['structure']
    def fmt(x,u=100):
        if x is None:return '—'
        a,m,h=np.asarray(x)*u
        return f'{a:.3f} [{m:.3f}, {h:.3f}]'
    def raw(x):return fmt(x,1)
    def line(*a):return '| '+' | '.join(map(str,a))+' |'
    def header(*a):return '\n'+line(*a)+'\n'+line(*['---']*len(a))
    t=[f"## {tag} · {N} 对留出对象",f"稳定异色 {b['diff']} 对，稳定同色 {b['same']} 对。严格合格 {b['strict']} 对。按先后顺序筛选的各步数量为 {e['funnel']}。",
       header('读出','物名正确 %','目标 / 对手 / 其余','目标 %','净胜 %','目标对对手分差','稳定同色命中 %')]
    for k in ('direct','label','ordinal'):
        j=b[k];t.append(line(k,fmt(j.get('name')),j['outcomes'],fmt(j['color']),fmt(j['net']),raw(j['margin']),fmt(j['stableSame'])))
    t.append(header('操作','物名选对时三色计数','物名选错时三色计数','物名和点名色均对','其中指向颜色错','颜色命中减直接点名（点）'))
    for k,lab in [('label','letter'),('ordinal','ordinal')]:
        j=b[k];t.append(line(k,*j['conditional'],j['directNameGood'],j['failDespiteBoth'],fmt(e['position'][lab]['nameVsDirect'])))
    t.append(header('操作','第一位物名 %','第二位物名 %','A 在前物名 %','B 在前物名 %','A 在前颜色 %','B 在前颜色 %'))
    for k in ('letter','ordinal'):
        u=e['position'][k];t.append(line(k,*[fmt(u[a]['identity'])for a in ('first','second','Afirst','Bfirst')],*[fmt(u[a]['color'])for a in ('Afirst','Bfirst')]))
    t.append(header('与自体响应比较','R %','操作内 R %','负半步 R %','正半步 R %'))
    for k in ('donor','wrong','noise','negative','fixedQ','freeQ'):
        t.append(line(k,*[fmt(r[k][a])for a in ('raw','within','minus','plus')]))
    t.append(header('异物优于','错配（点）','乱序（点）','取负（点）','Q 中点（点）'))
    t.append(line('正确操作',*[fmt(r['advantage'][a])for a in ('wrong','noise','negative','fixedQ')]))
    t.append(header('四个固定供体','雪和草','牛奶和番茄','天空和巧克力','柠檬和灰烬'))
    for k in ('donor','wrong','freeQ'):t.append(line(k,*map(fmt,r[k]['perDonor'])))
    t.append(header('分组','对数','异物 R %','错配 R %','供体目标色差变化','错配目标色差变化','二者的差','目标方向正确 %'))
    for k in ('qualified','labelOK','stableDifferent','otherDiff','stableSame'):
        if k not in l:continue
        x=l[k];t.append(line(k,x['n'],fmt(x['donor']),fmt(x['wrong']),raw(x.get('ownColor')),raw(x.get('wrongColor')),raw(x.get('signedAdv')),fmt(x.get('positive'))))
    t.append(header('个体预报','物名 %','嵌入 %','hs8 %','hs14 %','最近邻 %','hs14 胜物名（点）','hs14 胜嵌入（点）','过门'))
    for k in tasks:
        m=p[k];t.append(line(k,*[fmt(m[x]['R'])for x in [*methods,'nearest']],fmt(m['adv']['names']),fmt(m['adv']['e0']),m['passed']))
    t.append(header('hs14','SSE','SST','去均值余弦','预测/实际长度','相对训练均值 R %'))
    for k in tasks:
        m=p[k];a=m['h14'];t.append(line(k,round(a['sse'],5),round(m['sst'],5),raw(a['cos']),raw(a['relative']),fmt(a['vsTrainMean'])))
    t.append(header('能量','共同 %','接收者 %','供体 %','联合余项 %','去操作均值后接收者 %','顺序奇分量 %'))
    for k in tasks:
        x=s[k];t.append(line(k,*[f'{100*x[j]:.3f}'for j in ('constant','receiver','donor','joint')],fmt(x['receiverAfterCenter']),fmt(x['odd'])))
    t+=['',f"自体小步相对自然变化长度 {fmt(r['relativeSize'])}%，复现自然态变化的 R 为 {fmt(r['selfVsNatural'])}%。半步斜率对整步斜率的 R 为 {fmt(d['slope'])}%，曲率为 {fmt(d['curve'])}%。",
      f"用另三供体在同一接收者的实测响应均值重建第四个，操作内 R 为 {fmt(l['otherDonorsWithin']['R'])}%。该读数使用已测终点，不能解释成提前预测。",
      f"稳定同色条件的中点首选原色与变色计数为 {z['signs'].get('same')}。eligible 表示中点命中原色的接收顺序乘以四个供体和两个方向。"]
    t.append(header('供体半差两两余弦均值','提示 K','提示 V','末位 Q'))
    for j in range(12):t.append(line('B'+str(j+14),*[round(a['perLayer'][j],5)for a in z['source'].values()]))
    return '\n'.join(t)
if __name__=='__main__':
    check_write(R,1<<28)
    out=['# P4715 本地数值表','主表按 80 对留出物体为抽样单位，方括号为按物体对重抽 4,000 次的 98.33% 区间。行为条件分母用各自物体对数乘 8。净胜指目标色首选率减对手色首选率。物名正确与颜色命中来自不同问尾。自体指受体自己的 A/B 半差，异物指固定供体的半差，错配指同供体反转标签再配平。自由 Q 使用其自身中点和自身救援目标。方向、增益、曲率、有符号响应的定义见[主报告](README.md)。']
    for tag in MODELS:out.append(table(tag))
    (R/'appendix.md').write_text('\n\n'.join(out)+'\n','utf8')
