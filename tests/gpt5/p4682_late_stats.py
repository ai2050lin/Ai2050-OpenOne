"""Paired factorial on the same double holdout, no extra sample count."""
from p4682_panel import *
from p4680_metrics import Group,endpoint

def analyze(tag):
    path=B/(tag[0]+'l')
    for f,h in read(path/'done.json').items():assert sha(path/f)==h
    src=B/tag[0]
    assert read(path/'audit.json')['dev']==sha(src/'done.json')
    rows=read(B/f'{tag}_test.json')
    a=dict(np.load(path/'arms.npz'))
    s=np.array([row['source']for row in rows])
    t=np.array([row['goal']for row in rows])
    m=s!=t
    groups=np.arange(len(rows))//16
    g=Group(groups,m)
    ok=(a['base'].argmax(1)==s)
    good=ok&ok[np.arange(len(rows))^4]&m
    same=ok&~m
    ep={k:endpoint(v.astype(float),s,t) for k,v in a.items()}
    summary={}
    d={k:v['margin'] for k,v in ep.items()}
    for k,vals in ep.items():
        win=vals['win']==t
        summary[k]=dict(n=int(win[m].sum()),correct=int(win[good].sum()),harm=int((~win&same).sum()),
                        m=g.stat(d[k]),rate=g.stat(win),blocked=int(vals['blocked'][m].sum()))
    contrasts={}
    for name,x in dict(overLate=d['both']-d['late'],overEarly=d['both']-d['bridge'],
                       cut=d['ctrl']-d['cut'],keep=d['keep']-d['ctrlkeep'],
                       interaction=d['both']-d['bridge']-d['late']+d['base'],
                       V=d['V']-d['bridge'],K=d['K']-d['bridge'],suffix=d['suffix']-d['bridge'],
                       lost=d['both']-d['cut'],recovered=d['keep']-d['none']).items():
        values=g.samples(x)/g.samples(np.ones(len(x)))
        contrasts[name]=dict(estimate=g.stat(x),adjusted=np.quantile(values[1:],[.025/8,1-.025/8]).tolist())
    passed=summary['both']['rate'][0]>.60 and all(contrasts[k]['adjusted'][0]>0 for k in ('overLate','overEarly','cut','keep'))
    rows2=[]
    for i in range(len(rows)):
        row=dict(i=i,material=groups[i],text=rows[i]['text'],pair=int(good[i]),fromColor=colors[s[i]],toColor=colors[t[i]])
        row.update({k:d[k][i] for k in d})
        rows2.append(row)
    with open(B/f'{tag}_late.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows2[0]))
        w.writeheader()
        w.writerows(rows2)
    report=dict(passed=bool(passed),branches=summary,tests=contrasts,first={k:v[0].tolist() for k,v in a.items()})
    write(B/f'{tag}_late.json',report)
    print(tag,passed,summary['both'],contrasts['overLate'],contrasts['cut'],contrasts['keep'])
if __name__=='__main__':
    for tag in sys.argv[1:] or models:analyze(tag)
