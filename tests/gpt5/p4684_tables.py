"""Reproducible per-model tables and same-sample comparison."""
from p4684_panel import *
def fmt(arr):
    if not arr:return '—'
    return '%.4f [%.4f, %.4f]'%tuple(arr)
def table(tag):
    route,dose,extra,audit=[read(B/f'{tag}_{name}.json')for name in ('route','dose','extra','audit')]
    lines=['# '+tag+' · P4684','',
        '每格顺序为末位 H、材料跨度并集 A、其余记录 R、提问前文 Q。1 为互换后的来源。K/V 单换以 1000 为起点。目标领先量 m 按十一色中的其他最高色计算。双对指两种分配的原生答案均正确。同色损伤的分母为原题正确的同色行。']
    for r,title in [(route,'16 格与材料 K/V'),(dose,'hs[8] 等幅复核')]:
        lines+=['','### '+title,'',f"异色 {r['n']} 行，原对 {r['correct']}，双对 {r['strong']} 行、{r['strongPairs']} 对。原对同色 {r['same']} 行。区间按 32 对重抽。",'',
                '|条件|m 和 95% 区间|目标胜出|双对胜出|第三色阻挡|同色损伤|首题 m|','|---|---|---:|---:|---:|---:|---:|']
        for name,v in r['arms'].items():
            lines.append(f"|{name}|{fmt(v['m'])}|{v['wins']}|{v['strong']}|{v['blocked']}|{v['harm']}|{v['first']:.4f}|")
        lines+=['','|对比|均值及 95% 区间|99.375% 区间|等宽材料 95%|双对 95%|','|---|---|---|---|---|']
        for name,v in r['tests'].items():
            lines.append('|%s|%s|[%.4f, %.4f]|%s|%s|'%(name,fmt(v['value']),*v['adj'],fmt(v['equal']),fmt(v['strong'])))
    lines+=['','预设检验为 record、query、local、high。其余仅作辅助检查。分解明细见对应 JSON。','',
            '### 从单条文本预测','',
            '|方法|自然答案一致|换料赢家一致|第三色一致|最强路一致|记录增益 MAE|增益符号|','|---|---|---|---|---|---|---|']
    for name,p in route['prediction'].items():
        lines.append('|'+name+'|'+'|'.join(fmt(p[k])for k in ['original','winner','third','route','mae','sign'])+'|')
    e=extra['all']
    lines+=['',f"事后开发固定路 {extra['prior']}（0 末位、1 完整记录、2 问题）命中 {fmt(e['baseline'])}，开发增益中位数 {extra['med']:.3f} 的 MAE 为 {fmt(e['fixedMAE'])}。",
            '','### 交互的评分依赖性','','|交互|十一色 m|目标减原色 d|','|---|---|---|']
    for name,v in extra['comp'].items():lines.append('|'+name+'|'+fmt(v)+'|'+fmt(extra['fixed'][name])+'|')
    lines+=['','### B28–35 候选群的乘积变化重建','','以自然互换为参照，报告相对零变化的平方误差降低率。每格依次为仅末位、末位加记录、末位加问题。','','|块|异色|同色|','|---|---|---|']
    for i in range(8):
        lines.append(f"|B{i+28}|"+'|'.join(' / '.join(f'{x:.2%}'for x in extra[k][i])for k in ['diff','same'])+'|')
    n=route['natural']
    lines+=['','### 自然物体换问部位','',f"共 {n['n']} 行，原题对 {n['correct']}，两问均对 {n['strong']}。异色 {n['diff']} 行。记录段完全相同。",'',
            '|条件|异色目标胜出|异色 m|同色损伤|','|---|---:|---|---:|']
    for name,v in n['arms'].items():lines.append(f"|{name}|{v['wins']}|{fmt(v['m'])}|{v['harm']}|")
    lines+=['','自然题预测命中（与模型一致，原问 / 换问）','']
    lines.extend(f"- {k} {v[0]} / {v[1]}，各以 128 为分母"for k,v in n['forecast'].items())
    (B/f'{tag}_tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
def align():
    out={}
    for tag in models:
        with (B/f'{tag}_route.csv').open(encoding='utf-8-sig')as f:
            for z in csv.DictReader(f):
                i=int(z['row'])
                v=out.setdefault(i,dict(row=i,text=z['input'],goal=z['target']))
                assert v['text']==z['input'] and v['goal']==z['target']
                for name in ['0000','1000','1100','1110','1111','1001','predWin','actualWin','route','predRoute','gain','predGain','qualified']:
                    v[tag+'_'+name]=z[name]
        with (B/f'{tag}_dose.csv').open(encoding='utf-8-sig')as f:
            for z in csv.DictReader(f):
                v=out[int(z['row'])]
                assert v['text']==z['input']
                for name in ['E','local','highE','rescue','highRandom']:v[tag+'_'+name]=z[name]
    with (B/'aligned.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out.values())
if __name__=='__main__':
    for tag in models:table(tag)
    align()
