"""Full numerical supplement. Main and lexical-disjoint panels never pooled."""
from p4714_score import *
from p4714_disjoint import L
def calc(base,tag):
    def get(k):return read(base/f'{tag}_{k}.json')
    number='追加隔离组'if base==L else '主试'
    s=get('summary');c=s['causal'];b=s['behavior'];f=get('factor')
    v=get('direction');p=s['predict'];u=get('robust');d=get('detail')
    w=get('receiver')
    def fmt(a,m=100):
        if a is None:return '—'
        x,lo,hi=np.array(a)*m
        return f'{x:.2f} [{lo:.2f}, {hi:.2f}]'
    def val(x):return fmt(x,1)
    def row(*a):return '| '+' | '.join(map(str,a))+' |'
    def head(*a):return row(*a)+'\n'+row(*['---']*len(a))
    lines=[f'## {number} · {tag}',f"单问稳定 {b['colorStable']}/96，稳定异色 {b['pairs']}/48。自然标签互换后改变赢家 {d['naturalChanged']}/384 行，双向配对只计一半。自然赢家计数为 {d['winner']['000']}。",
        head('条件','指令','选中物名 /192','颜色目标 / 另一物 / 其他','净胜率 %','物名正确时三色计数','两种指令物名都对 %')]
    keys={'test':'无提示','support':'提示支持','conflict':'提示冲突','ABold':'Group AB','ABnew':'Tag AB','XYold':'Group XY'}
    for k,name in keys.items():
        if k not in b:continue
        for r in ('same','other'):
            a=b[k][r];lines.append(row(name,r,a['nameHits'],a['counts'],fmt(a['color']),a['nameOK_color'],fmt(b[k]['both'])))
    lines+=['',head('八格正交对比','直接匹配系数','目标系数','同指目标领先','反指目标领先','直接匹配变化能量 %','目标变化能量 %')]
    for k in ('test','ABold','XYold','ABnew'):
        if k not in f:continue
        for j in ['name','color']:
            a=f[k][j]
            if a:lines.append(row(k+' '+j,val(a['literal']['signed']),val(a['target']['signed']),val(a['same']),val(a['other']),fmt(a['literal']['share']),fmt(a['target']['share'])))
    lines+=['',head('路径','复现自然换标 R %','复现 111 R %','反向分量占比 %','同指字面分差变化','反指字面分差变化')]
    for k,a in v.items():
        lines.append(row(k,fmt(c['replay'].get(k)),fmt(c['sources'].get(k)),fmt(a['antiShare']),val(a['same']),val(a['other'])))
    lines+=['',head('条件','全换 RMS','单路相加 R %','加入两路交互 R %','异物救援 %','随机救援 %','优势百分点')]
    for k in ['all','same','other']:
        a=c[k];lines.append(row(k,val(a['rms']),*[fmt(a[j])for j in ('add','pair','peer','noise','advantage')]))
    lines+=['',head('中点补回方式','原始 R %','去操作均值 R %','去均值余弦','个体分量占比 %')]
    for k,a in w.items():lines.append(row(k,fmt(a['rawR']),fmt(a['centeredR']),val(a['cos']),fmt(a['centeredFraction'])))
    lines+=['',head('提前预测','物名 R %','嵌入 R %','hs8 R %','hs14 R %','hs14 比物名高多少点','hs14 比嵌入高多少点','hs14 强度 R %')]
    for k,a in p.items():
        if k=='passBoth':continue
        lines.append(row(k,*[fmt(a[j]['R'])for j in ('name','e0','h8','h14')],*[fmt(a['h14'][j])for j in ('vsName','vsE','strength')]))
    lines+=['',head('hs14 复核','去均值 SSE','去均值 SST','删一对范围 %','整对错排 p','预测/真实长度','归一化内积')]
    for k,a in u['scores'].items():
        x=a['h14'];e=d['relativeError'][k]
        lines.append(row(k,round(e['sse'],5),round(e['sst'],5),[round(100*t,3) for t in x['deleteOne']],round(x['permP'],4),round(x['ratio'],4),round(x['cos'],4)))
    lines+=['',head('B14–25 输出端','陈述 K / V 长度','提问 K / V 长度','查询 Q 长度','只换 S','只换 P','只换 Q','三路同换')]
    for j,a in enumerate(c['layers']):
        lines.append(row(f'B{14+j}',*[f'{a[k]:.3f} / {a[k+1]:.3f}'for k in (0,2)],round(a[4],3),*[round(c['trace'][k][j],3)for k in ('100','010','001','111')]))
    lines+=['','以上各层前五个数为输入源的换标差长度。最后四列为干预后的末十位状态与原样之差。各自先算整段欧氏长度，再取跨题均方根，受维数和尺度影响。不同模型、张量的绝对长度不作功能排名。']
    return '\n'.join(lines)
if __name__=='__main__':
    check_write(R,1<<28)
    body=['# P4714 数值附录','同指与反指为两种关系要求。方括号为 98.33% 重抽区间。效应、相加保真和救援率均为相对平方误差降幅。负数表示误差增加。— 为未定义比较。物名列为二选一首词元，颜色列仅统计合格物体对，自然换标及路径复演则取全体。物名和颜色来自不同题尾。','字面分差为换标后新匹配物颜色减另一颜色，反指预期为负。反向分量衡量同指与反指下操作变化的半差能量占比。all 为每套 384 行。模型层号从零开始。具体操作定义与判据见 [报告](README.md)。']
    for base in (R,L):
        for tag in MODELS:body.append(calc(base,tag))
    (R/'appendix.md').write_text('\n\n'.join(body)+'\n','utf8')
