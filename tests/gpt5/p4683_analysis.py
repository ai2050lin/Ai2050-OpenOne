"""Cluster-resampled estimands, preserving receiver, item and frame alignment."""
from p4683_atlas import *
def strict(g,x):
    v=g.samples(x)/g.samples(np.ones_like(x,float))
    return [float(v[0]),*np.quantile(v[1:],[.004,.996]).tolist()]
def analyze(tag):
    path=B/tag[0]
    for key,h in read(path/'done.json').items():assert sha(path/key)==h
    doc=read(B/f'{tag}.json')
    n=doc['n'];rows=doc['rows'][:n];ix=np.arange(n)
    fit=np.load(B/f'{tag}_fit.npz')
    g,s,t=labels(rows)
    raw=np.load(path/'scores.npy')
    z=raw[:n].astype(float)
    y={k:v.astype(float) for k,v in np.load(path/'arms.npz').items()}
    y.update(base=z,free=z[ix^1])
    site=dict(np.load(path/'site.npz'))
    ep={k:endpoint(v,s,t) for k,v in y.items()}
    margin={k:m['margin'] for k,m in ep.items()}
    win={k:m['win']==t for k,m in ep.items()}
    ok=z.argmax(1)==s
    anon=raw[[r['anon'] for r in rows]].argmax(1)==s
    eligible=ok&ok[ix^1]&~(anon&anon[ix^1])
    diff=(s!=t)
    teach=ok&diff
    keep=ok&~diff
    primary=Group(g,diff);qualified=Group(g,diff&eligible)
    both=Group(g,np.ones(n,bool))
    d=dict(n=n,changed=int(diff.sum()),correct=int(teach.sum()),qualified=int((diff&eligible).sum()),
           groups=qualified.n,anon=int((diff&anon).sum()),keep=int(keep.sum()),effects={},pairs={},sens={},forecasts={},tests={})
    d['consistent']=primary.stat((ep['base']['win']==ep['base']['win'][ix^2]).astype(float))
    for k,m in ep.items():
        d['effects'][k]=dict(m=primary.stat(m['margin']),win=int((win[k]&diff).sum()),above=int((y[k][ix,t]>y[k][ix,s])[diff].sum()),
                   blocked=int(m['blocked'][diff].sum()),hits=int((win[k]&teach).sum()),damage=int((~win[k]&keep).sum()),
                   qualified=qualified.stat(m['margin']) if qualified.n else None)
    for a,b in [('J','order'),('align','order'),('align','sham'),('align','shift'),('rot','order'),('shift','order'),
                ('raw','order'),('J','align'),('J','R')]+[(part+kv,'order') for part in ['body','tail','all'] for kv in ['K','V','KV']]:
        v=margin[a]-margin[b]
        d['pairs'][a+'-'+b]=primary.stat(v)
        if a=='align':d['tests'][a+'-'+b]=strict(primary,v)
    d['cos']={k:primary.stat(x) for k,x in site.items() if k.startswith('cos_')}
    kl=dict(np.load(path/'kl.npz'))
    d['kl']={k:primary.stat(x.astype(float)) for k,x in kl.items()}
    d['natural']={k:primary.stat((ep['base']['margin']-ep[k]['margin'])) for k in kl}
    d['route']={k:primary.stat(x) for k,x in site.items() if k.startswith('hs')}
    for label in ['plus','order']:
        h=lambda i:margin[label+format(i,'03b')]
        d['sens'][label]=dict(GU_attOn=primary.stat(h(7)-h(5)-h(6)+h(4)),GU_attOff=primary.stat(h(3)-h(1)-h(2)+h(0)),
                  three=primary.stat(h(7)-h(5)-h(6)+h(4)-h(3)+h(1)+h(2)-h(0)),
                  att=primary.stat(h(7)-h(3)),gate=primary.stat(h(7)-h(5)),up=primary.stat(h(7)-h(6)),
                  all=primary.stat(h(7)-h(0)))
        center=lambda x:x-x.mean(-1,keepdims=True)
        norms=[np.linalg.norm(center(y[label]-y[label+'cut'+name]),axis=1) for name in ['sel','ctrl']]
        d['sens'][label]['specific']=primary.stat(norms[0]-norms[1])
    for k in ['R','J']:
        d.setdefault('rates',{})[k]=[both.samples(win[k]&teach)/both.samples(teach),both.samples(keep&~win[k])/both.samples(keep)]
    rates=d.pop('rates')
    rate=np.minimum(rates['R'][0],rates['J'][0])
    a,b=[rate*v/u for u,v in rates.values()]
    d['matched']=[interval(v) for v in [rate,a,b,b-a]]
    d['cells']=cells(site,fit,rows,ix,g)
    d['tests']['sign']=d['cells']['plus1']['strict']
    for k in (0,8,20):
        file=path/f'forecast{k}.npz'
        assert sha(file)==read(file.with_suffix('.json'))['digest']
        pred=dict(np.load(file))
        scores={}
        for model,values in pred.items():
            r={}
            for j,name in enumerate(['base','J','order','plus']):
                p=values[:,j*11:j*11+11].astype('d')
                point=endpoint(p,s,t);truth=ep[name]
                err=abs(point['margin']-truth['margin'])
                third=(point['third']==truth['third']).astype(float)
                a=diff&truth['blocked'];b=diff&point['blocked']
                r[name]=dict(mae=primary.stat(err),third=primary.stat(third),winner=primary.stat((p.argmax(1)==truth['win']).astype(float)),
                     alarms=[int(a.sum()),int(b.sum()),int((a&b).sum()),int((a&(third>0)).sum())])
                if name=='J':reference=point['margin']
                if name=='order':
                    sign=(np.sign(point['margin']-reference)==np.sign(margin['order']-margin['J'])).astype(float)
                    r['sign']=primary.stat(sign)
                    scores[model]=[-err,third,sign]
            pred_delta=values[:,44:]
            actual=(site['plus1g']*site['plus1u']-site['g0']*site['u0'])[:,:64]
            def deviation(v):return v-v.reshape(-1,8,64).mean(0)[ix%8]
            den=(deviation(actual)**2).sum(1)
            r['recovery']=primary.stat(den-(deviation(actual-pred_delta)**2).sum(1),den)
            d['forecasts'][model+str(k)]=r
        if k==20:
            for base in ['mean','position','plain','shuffle','lex']:
                d['tests']['over_'+base]=[strict(primary,u-v) for u,v in zip(scores['role'],scores[base])]
    write(B/f'{tag}_summary.json',d)
    track(tag,False)

def cells(site,fit,rows,ix,groups):
    # For fixed queried material, cycle the other slot through its other two materials.
    # Three cycle edges count each unordered pair once per fixed material and frame.
    pair=np.array([i+(8 if r['b']<2 else -16) if not r['inner'] else i+(24 if r['a']<2 else -48) for i,r in enumerate(rows)])
    assert all(rows[i]['group']==rows[j]['group'] and i%8==j%8 and rows[i]['mat'][rows[i]['inner']] for i,j in enumerate(pair))
    subset=Group(groups,np.ones(len(ix),bool))
    g,u=site['g0'].astype(float),site['u0'].astype(float)
    threshold=.1*fit['scale'].reshape(1,-1)
    result={}
    per_unit={}
    for name in ('plus0','plus1','order0','order1'):
        G,U=site[name+'g'].astype(float),site[name+'u'].astype(float)
        terms=[(G-g)*u,(U-u)*g,(G-g)*(U-u)]
        dz=G*U-g*u
        assert abs(dz-sum(terms)).max()<1e-6
        cancel=1-abs(dz)/(sum(abs(v) for v in terms)+1e-20)
        flip=(dz*dz[pair]<0)&(abs(dz)>=threshold)&(abs(dz[pair])>=threshold)
        per_unit[name+'flip']=flip.mean(0)
        per_unit[name+'cancel']=cancel.mean(0)
        rate=flip.reshape(-1,2,64).mean(2)
        gap=rate[:,0]-rate[:,1]
        result[name]=dict(rates=[subset.stat(v) for v in rate.T],gap=subset.stat(gap),strict=strict(subset,gap),
             cancel=subset.stat(cancel[:,:64].mean(1)),first=flip[:,0].mean().item(),
             unitcases=[[i,*[float(v[i,0]) for v in [g,u,G,U,*terms,dz]]] for i in [8,16,10,18]])
    result['pairCount']=len(ix)*64
    return result

if __name__=='__main__':
    for tag in sys.argv[1:] or models:analyze(tag)
