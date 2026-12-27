"""Publish primary contrasts only where defined and keep supplementary masks explicit."""
import p4680_metrics as metrics
from p4680_mechanism import *
from p4680_audit import check

def report(tag):
    evaluate(tag)
    analyze(tag)
    # Discard the superseded columns from the frozen exporter. Only fill
    # supplementary effects on the paired, independently replayed rows.
    path=B/f'{tag}_cases.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        cases=list(csv.DictReader(stream))
    fixed=np.load(B/(tag[0]+'r')/'revised.npz')
    ix=fixed['ix']
    s,t=classes(read(B/f'{tag}_test.json')['rows'][:len(cases)])
    for k in ('equal1','other1','equal2','other2'):
        for row in cases:row[k]=''
        for i,v in zip(ix,endpoint(fixed[k],s[ix],t[ix])['margin']):
            assert int(cases[i]['row'])==i
            cases[i][k]=float(v)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    doc=read(B/f'{tag}_summary.json')
    # The supplemental transfer is valid only in complete pairs; use its separate file.
    for kind,data in doc.items():
        if data['protect']['matched'][0]==0:
            data['protect'].update(matched=None,A=None,joint=None,saving=None,valid=0)
        for k in ('equal1','other1','equal2','other2'):
            data['effects'].pop(k,None)
    write(B/f'{tag}_summary.json',doc)
    check(tag)

def fmt(v):
    if v is None:return '样本不足'
    return '%.3f [%.3f, %.3f]'%tuple(v)
def tables(tag):
    doc=read(B/f'{tag}_summary.json')
    ex=read(B/f'{tag}_mechanism.json')
    text=[f'# P4680 · {tag}','E 为固定接收者末位的原问状态。对照含全问自由重算 free。边界为目标色减最强其余色，区间为逐项组重抽 95%。']
    def p(line):text.append(line)
    for name,m in doc.items():
        p(f"## {name}  /  {m['changed']} 条异色问句")
        p(f"原题答对 {m['correct']}，匿名答对 {m['anon']}，同顺序两问都对 {m['pairs']} 对，强资格 {m['strong']} 个对象、{m['groups']} 组。")
        p('|干预|目标色领先量|目标胜出|被第三色阻挡|强资格领先量|\n|---|---|---|---|---|')
        for k,r in m['effects'].items():
            p(f"|{k}|{fmt(r['margin'])}|{r['wins']}|{r['blocked']}|{fmt(r['strong'])}|")
        p('\n|差值|全异色|强资格|\n|---|---|---|')
        for k,r in m['contrasts'].items():
            p(f"|{k}|{fmt(r['all'])}|{fmt(r['strong'])}|")
        q=m['protect']
        p(f"\n原正确异色 {q['N']}，同色 {q['S']}。各方案 [切换数, 损伤数] 为 {q['counts']}。")
        p(f"等切换率 {fmt(q['matched'])}，A损伤 {fmt(q['A'])}，联合损伤 {fmt(q['joint'])}，A减联合 {fmt(q['saving'])}。")
        p('\n|终点|特征|边界 MAE|赢家命中|最高第三色命中|实际受阻行猜中阻挡色|受阻检出／报警|\n|---|---|---|---|---|---|---|')
        for k,r in m['predict'].items():
            for label in ['constant','joint0','joint8','bag20','joint20']:
                t=r[label]
                p(f"|{k}|{label}|{fmt(t['mae'])}|{fmt(t['top'])}|{fmt(t['third'])}|{t['actualThird']}/{t['total']}|{t['tp']}/{t['alerts']}|")
        for label in ['vsjoint0','vsbag20']:
            t=m['predict']['joint'][label]
            p(f"\n联合 hs20 {label} 边界 MAE 降幅 {fmt(t['mae'])}，第三色命中增益 {fmt(t['third'])}。")
    r=ex['transfer']
    p(f"\n## 跨材料补充对照\n\n有效行 {r['rows']}，配对组 {r['groups']}。原材料目标优势 {fmt(r['identical'])}，同色异材料优势 {fmt(r['different'])}，后者胜率差 {fmt(r['win'])}。")
    for name in ('plus','joint'):
        item=ex[name]
        p(f"\n## B28 / {name}\n\n乘积变化按 Gate、Up、交叉项的投影份额依次为 "+'、'.join(fmt(t) for t in item['shares'])+'。')
        p('\n|能量对象|共同|问法与顺序|材料组|原材料|目标材料|交互|\n|---|---|---|---|---|---|---|')
        for k in ['components','control','scores']:
            p('|'+k+'|'+'|'.join('%.4f'%item[k][j] for j in ['common','form','set','source','target','interaction'])+'|')
    p('\n## 固定 +d 的64单元响应预报\n')
    for k,v in ex['plus']['forecast'].items():p(f"- {k} 的去共同项 R 为 {fmt(v)}")
    (B/f'{tag}_tables.md').write_text('\n'.join(text)+'\n','utf8')
if __name__=='__main__':
    for tag in sys.argv[1:] or models:
        report(tag)
        tables(tag)
