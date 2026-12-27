"""Summaries of the fixed path. The material family, not the row, is resampled."""
from p4682_panel import *
from p4680_metrics import Group,endpoint
def calc(tag):
    path=B/tag[0]
    dev=B/(tag[0]+'t')
    for d in [path,dev]:
        for f,h in read(d/'done.json').items():assert sha(d/f)==h
    rows=read(B/f'{tag}_test.json')
    arms={k:m.astype(float) for k,m in np.load(path/'arms.npz').items()}
    z=arms['base']
    n=len(rows)
    ix=np.arange(n)
    lab=np.array([r['group'] for r in rows])
    s=np.array([r['source'] for r in rows])
    y=np.array([r['goal'] for r in rows])
    assert (s[ix^4]==y).all()
    mask=s!=y
    ok=z.argmax(1)==s
    strong=mask&ok&ok[ix^4]
    g=Group(lab,mask)
    clean=Group(lab,strong)
    same=Group(lab,~mask&ok)
    def trip(v):return [g.stat(v),clean.stat(v)]
    ep={k:endpoint(m,s,y) for k,m in arms.items()}
    m={k:q['margin'] for k,q in ep.items()}
    def contrast(v):
        vals=g.samples(v)/g.samples(np.ones(n))
        return dict(diff=trip(v),adjusted=np.quantile(vals[1:],[.025/6,1-.025/6]).tolist())
    tests={k:contrast(m[a]-m[b]) for k,a,b in [
        ('main','bridge','base'),('necessity','ctrl','cut'),('sufficiency','keep','ctrlkeep'),
        ('total','free','base'),('gap','free','bridge'),('groupLoss','bridge','cut'),('groupRecover','keep','none'),
        ('early','early','base'),('middle','middle','base'),('K','K','base'),('V','V','base'),
        ('late','free','full'),('carry','full','bridge'),('orderGap','joint','order'),
        ('byText','text','order'),('byTail','tail','order'),('byBoth','both','order')]}
    for key,a,b in [('KV','K','V'),('temporal','early','middle')]:
        tests[key]=contrast(m['bridge']-m[a]-m[b]+m['base'])
    scores={}
    for k,q in ep.items():
        win=q['win']==y
        scores[k]=dict(margin=g.stat(m[k]),success=int(win[mask].sum()),strong=int(win[strong].sum()),
                harm=int((~mask&ok&~win).sum()),blocked=int(q['blocked'][mask].sum()))
    kl0=dict(np.load(path/'kl.npz'))
    kl={k:g.stat(v) for k,v in kl0.items()}
    kl.update(fraction=g.stat(kl0['retain'],kl0['zero']),specific=g.stat(kl0['remove']-kl0['match']))
    devZ=np.load(dev/'arms.npz')
    prior=np.load(prev/tag[0]/'arms.npz')
    dr=read(B/f'{tag}_train.json')
    dindex=[r['prior'] for r in dr]
    assert abs(prior['order'][dindex]-devZ['order']).max()<.005
    report=dict(n=int(mask.sum()),correct=int((ok&mask).sum()),strong=int(strong.sum()),groups=clean.n,
        same=int((~mask&ok).sum()),scores=scores,tests=tests,kl=kl,
        naturalOrder=g.stat(z.argmax(1)==z[ix^2].argmax(1)),response={},prediction={})
    sites=np.load(path/'sites.npz')
    for j in range(28,36):
        a=sites['swap'+str(j)]-sites['nat'+str(j)]
        b=sites['swapctl'+str(j)]-sites['ctl'+str(j)]
        report['response'][j]=[g.stat(np.linalg.norm(v,axis=1)) for v in [a,b]]
    true=ep['bridge']
    loss=m['bridge']-m['cut']
    pred={}
    for j in (0,8,20):
        f=path/f'forecast{j}.npz'
        assert sha(f)==read(f.with_suffix('.json'))['digest']
        for key,v in np.load(f).items():
            a,b,c=[endpoint(x,s,y) for x in np.split(v.astype(float),8,axis=1)[:3]]
            err=abs(b['margin']-true['margin'])
            block=b['blocked']
            e=b['margin']-c['margin']
            pred[key+str(j)]=dict(mae=err,third=(b['third']==true['third']).astype(float),effect=abs(e-loss),
                    top=(b['win']==true['win']).astype(float),sign=(np.sign(e)==np.sign(loss)).astype(float))
            report['prediction'][key+str(j)]={k:g.stat(val) for k,val in pred[key+str(j)].items()}
            report['prediction'][key+str(j)].update(alert=int(block[mask].sum()),tp=int((block&true['blocked']&mask).sum()))
            if key=='role' and j==20:p=b;forecast=e
    report['comparison']={k:{k2:g.stat(v-pred['role20'][k2]) for k2,v in pred[k].items()} for k in ('order20','bag20','shuffle20','constant20','role0')}
    report['qualification']=[]
    for k in [0,1]:
        use=(ix//8%2==k)&mask
        report['qualification'].append(dict(n=int(use.sum()),correct=int(ok[use].sum()),strong=int(strong[use].sum()),
            gain=float((m['bridge']-m['base'])[use].mean()),switch=int((ep['bridge']['win'][use]==y[use]).sum())))
    with open(B/f'{tag}_cases.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','family','prompt','donor','baseColor','goal','natural','bridgeWin','third','predWin','predThird','predMargin','predLoss','pairOK',*m])
        for i,row in enumerate(rows):
            w.writerow([i,lab[i],row['text'],i^4,*[colors[v[i]] for v in [s,y,ep['base']['win'],true['win'],true['third'],p['win'],p['third']]],
                        p['margin'][i],forecast[i],int(strong[i]),*[a[i] for a in m.values()]])
    def example(data,i,source,target):
        result={}
        for k,v in data.items():
            a=v[i]
            c=max((j for j in range(11) if j!=target),key=a.__getitem__)
            result[k]=[colors[a.argmax()],float(a[source]),float(a[target]),colors[c],float(a[c]),float(a[target]-a[c])]
        return result
    report['snow']=example(devZ,0,dr[0]['source'],dr[0]['goal'])
    report['new']=example(arms,0,s[0],y[0])
    report['firstPred']=[float(p['margin'][0]),colors[p['third'][0]]]
    write(B/f'{tag}_summary.json',report)
    print(tag,report['strong'],report['groups'],scores['bridge'],tests['main'],tests['necessity'],tests['sufficiency'])
if __name__=='__main__':
    for model in sys.argv[1:] or models:calc(model)
