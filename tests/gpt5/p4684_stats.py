"""Scores for actual interventions and single-input forecasts. Resample whole pairs."""
from p4684_panel import *
from p4680_metrics import Group,endpoint
from itertools import combinations
def scores(tag,dose=False):
    rows=read(B/f'{tag}.json')
    stage=B/(tag[0]+('i' if dose else ''))
    for f,digest in read(stage/'done.json').items():assert sha(stage/f)==digest
    audit=read(stage/'audit.json')
    ids=audit.get('indices',list(range(len(rows))))
    rows=[rows[i] for i in ids]
    z={k:v.astype(float) for k,v in np.load(stage/'arms.npz').items()}
    group=np.array([r['group'] for r in rows])
    src=np.array([r['source'] for r in rows])
    goal=np.array([r['goal'] for r in rows])
    equal=np.array([bool(r['spans']) and len(r['spans'][0])==len(r['spans'][1])for r in rows])
    mask=group<32
    same=(group>=32)&(group<44)
    natural=group>=44
    ix=np.arange(len(rows))
    ep={k:endpoint(v,src,goal) for k,v in z.items()}
    m={k:q['margin'] for k,q in ep.items()}
    base='base' if dose else '0000'
    correct=ep[base]['win']==src
    strong=correct&correct[ix^np.where(natural,1,4)]
    g=Group(group,mask)
    summary=dict(n=int(mask.sum()),pairs=g.n,correct=int((mask&correct).sum()),strong=int((mask&strong).sum()),
                 strongPairs=Group(group,mask&strong).n,same=int((same&correct).sum()),equal=Group(group,mask&equal).n)
    def estimate(x):
        means=g.samples(x)/g.samples(np.ones(len(x)))
        return dict(value=g.stat(x),adj=np.quantile(means[1:],[.025/8,1-.025/8]).tolist(),
                    equal=Group(group,mask&equal).stat(x),strong=Group(group,mask&strong).stat(x))
    summary['arms']={}
    for k,v in ep.items():
        win=v['win']==goal
        summary['arms'][k]=dict(m=g.stat(m[k]),wins=int((win&mask).sum()),strong=int((win&strong&mask).sum()),
                       harm=int((~win&same&correct).sum()),blocked=int((v['blocked']&mask).sum()),
                       originalLost=int((mask&correct&(v['win']!=src)).sum()),first=m[k][0])
    detail=dict(row=ids,group=group,input=[r['text']for r in rows],source=[colors[i]for i in src],
                target=[colors[i]for i in goal],equal=equal,qualified=strong,**m)
    summary['first']={k:v[0].tolist() for k,v in z.items()}
    if dose:
        norms=np.load(stage/'norms.npz')
        for k in ['low','high','cos']:
            detail[k]=norms[k]
        summary['scale']=g.stat(norms['high']/norms['low'])
        tests=dict(local=('local','E'),high=('rescue','highE'),low=('lowN','E'),randomLow=('local','lowRandom'),
                  randomHigh=('rescue','highRandom'),restore=('rescue','E'),direct=('rescue','N'),lowVsRand=('lowN','lowRandom'))
        summary['tests']={k:estimate(m[a]-m[b])for k,(a,b)in tests.items()}
        summary['damage']={k:int(((v['win']!=goal)&(ep['rescue']['win']==goal)&mask).sum()) for k,v in ep.items()}
    else:
        tests=dict(record=('1110','1000'),query=('1111','1110'),H=('1111','0111'),A=('1111','1011'),
                   R=('1111','1101'),recordLast=('1111','1001'),Hfirst=('1000','0000'),K=('K','1000'),V=('V','1000'),
                   Afirst=('1100','1000'),Qfirst=('1001','1000'))
        summary['tests']={k:estimate(m[a]-m[b])for k,(a,b)in tests.items()}
        def factorial(values):
            out={}
            for i in range(1,16):
                subsets=[j for j in range(16) if j&i==j]
                interaction=sum((-1)**((i^j).bit_count())*values[f'{j:04b}'] for j in subsets)
                out[f'{i:04b}']=g.stat(interaction)
            return out
        summary['interactions']=factorial(m)
        summary['fixed']=factorial({k:q['lead'] for k,q in ep.items()})
        summary['kvInteraction']=g.stat(m['1100']-m['K']-m['V']+m['1000'])
        summary['natural']=dict(n=int(natural.sum()),correct=int((natural&correct).sum()),strong=int((natural&strong).sum()),
            diff=int((natural&(src!=goal)).sum()),arms={})
        for k in ['0000','1000','0001','1001']:
            summary['natural']['arms'][k]=dict(wins=int((natural&(src!=goal)&(ep[k]['win']==goal)).sum()),
               m=Group(group,natural&(src!=goal)).stat(m[k]),harm=int((natural&correct&(src==goal)&(ep[k]['win']!=goal)).sum()))
        def routing(grid):
            changes=np.stack([grid['1111']-grid[k] for k in ['0111','1001','1110']],axis=1)
            strength=np.linalg.norm(changes-changes.mean(-1,keepdims=True),axis=-1)
            return strength.argmax(1),strength
        route,norm=routing(z)
        detail.update(route=route,h=norm[:,0],record=norm[:,1],question=norm[:,2])
        summary['routes']=[int((mask&(route==i)).sum())for i in range(3)]
        summary['routeByFrame']=[[int((mask&(route==i)&((ix//8)%2==j)).sum())for i in range(3)]for j in range(2)]
        summary['norm']=[g.stat(v)for v in norm.T]
        sites=np.load(stage/'units.npz')
        summary['sites']={}
        for layer in range(28,36):
            baseZ=sites['0000_'+str(layer)].astype(float)
            goalZ=sites['1111_'+str(layer)]-baseZ
            den=(goalZ**2).sum(1)
            summary['sites'][layer]={}
            for k in ['1000','1110','1001']:
                diff=sites[k+'_'+str(layer)]-baseZ-goalZ
                summary['sites'][layer][k]=g.stat(den-(diff**2).sum(1),den)
        forecasts=np.load(B/f'{tag}_pred.npz')
        doc=read(B/f'{tag}_pred.json')
        assert sha(B/f'{tag}_pred.npz')==doc['digest']
        assert doc['time']<=read(stage/'plan.json')['start']
        summary['selected']={}
        for j in (0,1):
            use=mask&((ix//8)%2==j)
            summary['selected'][j]=sum(int(loc[2+loc[4]]==rows[u]['spans'][u%2][0])for u,loc in enumerate(forecasts['locations']) if use[u])
        pred={}
        for key in ['match','order','mean','shuffle','constant']:
            grid=dict(zip(doc['labels'],np.split(forecasts[key],16,axis=1)))
            guess=endpoint(grid['1111'],src,goal)
            gain=endpoint(grid['1110'],src,goal)['margin']-endpoint(grid['1000'],src,goal)['margin']
            direction=routing(grid)[0]
            actual=m['1110']-m['1000']
            pred[key]=dict(route=(direction==route).astype(float),winner=(guess['win']==ep['1111']['win']).astype(float),
                third=(guess['third']==ep['1111']['third']).astype(float),mae=abs(gain-actual),margin=abs(guess['margin']-m['1111']),
                sign=(np.sign(gain)==np.sign(actual)).astype(float),original=(grid['0000'].argmax(1)==ep['0000']['win']).astype(float))
            if key=='match':
                detail.update(predRoute=direction,predGain=gain,predWin=[colors[i]for i in guess['win']],gain=actual,
                              actualWin=[colors[i]for i in ep['1111']['win']])
                summary['alert']=[int((e&mask).sum())for e in [ep['1111']['blocked'],guess['blocked'],guess['blocked']&ep['1111']['blocked']]]
                summary['firstPred']=[int(route[0]),int(direction[0]),actual[0],gain[0],colors[guess['win'][0]]]
                summary['confusion']=[[int((mask&(route==i)&(direction==j)).sum()) for j in range(3)]for i in range(3)]
        summary['prediction']={key:{k:g.stat(v)for k,v in values.items()}for key,values in pred.items()}
        summary['comparisons']={key:{k:g.stat(pred['match'][k]-v)for k,v in values.items()}for key,values in pred.items()if key!='match'}
        summary['natural']['forecast']={key:[int((natural&(v[k]>0)).sum())for k in ['original','winner']]for key,v in pred.items()}
    out=B/(tag+('_dose' if dose else '_route'))
    write(out.with_suffix('.json'),summary)
    with out.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(detail.keys())
        w.writerows(zip(*detail.values()))
    print(out,summary['n'],summary['strongPairs'])
if __name__=='__main__':
    for tag in sys.argv[1:] or models:
        scores(tag)
        if (B/(tag[0]+'i')/'done.json').exists():scores(tag,True)
