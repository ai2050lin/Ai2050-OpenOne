"""P4746 registered contrasts; each 8-row group is one sampling unit."""
from p4746_panel import *
from tools.power_analysis import check_phase
import json
N=384*8
def groups(v):
    return v[:N].reshape(384,8,-1).mean(1)
def bounds(v):
    x=groups(v);rng=np.random.default_rng(4746)
    z=np.concatenate([x[rng.integers(0,384,(200,384))].mean(1)for i in range(50)])
    return np.quantile(z,[.025/12,1-.025/12],axis=0)
def geom6(v):
    x=v.reshape(-1,8,v.shape[-1]).astype(float)
    g=x@x.transpose(0,2,1)
    i=np.arange(8)
    def inner(a,b,c,d):return g[:,a,c]-g[:,a,d]-g[:,b,c]+g[:,b,d]
    def pair(j,k,l):
        def sim(m):
            den=inner(i,i^j,i,i^j)*inner(i^m,i^l,i^m,i^l)
            return inner(i,i^j,i^m,i^l)/np.maximum(np.sqrt(den.clip(0)),1e-12)
        return (sim(1)-sim(k)).ravel()
    return np.stack([pair(*a) for a in [(2,5,7),(4,7,3),(6,3,5)]],1)
def labels(x,g):
    a=x[:,:,:11].argmax(2)
    a[:,g>=11]=11+x[:,g>=11,11:].argmax(2)
    return a
def err(z,base,lab):
    x=z.astype(float)-base.astype(float)
    cost=lambda r:2*(center(r)**2).sum(-1)/(r.shape[-1]-1)
    return np.where(lab[None,:]>=11,cost(x[:,:,11:]),cost(x[:,:,:11]))
def masks(rows,y,full,gold):
    n=len(rows);i=np.arange(n)
    clean=np.array([all(not {r['ids'][j]for j in r['N']}&{rows[z^p]['ids'][j]for j in rows[z^p]['N']}for p in (1,3,5,7)) for z,r in enumerate(rows)])
    m=i<N;plant=np.array([r['domain']=='plant'for r in rows])
    Q=(n-N)//2;f=(i>=N)&(i<N+Q);s=i>=N+Q
    block=lambda a,j=8:a.reshape(-1,j).all(1).repeat(j)
    ok=block(y[0]==gold);both=block(y[0]==gold,2)
    length=np.array([len(r['N'])for r in rows]);family=np.array([r['family']for r in rows])
    qual=(abs(length[i^1]-length[i^5])<=1)&(family==family[i^4])
    return dict(main=m,daily=m&~plant,plant=m&plant,clean=m&block(clean),near=m&qual&clean,known=m&ok,
        correctBoth=m&both,full=m&block(full),q0=m&(i//32%2==0),q1=m&(i//32%2==1),
        flower=f,season=s,seasonKnown=s&both,seasonAll=s&ok,flowerKnown=f&both,
        dual=s&both&np.roll(both,Q),quad=s&ok&np.roll(ok,Q),seasonClean=s&block(clean))
def behavior(ok,q):
    # Counts are relative to the unmodified candidate or vocabulary winner matching the label.
    lost=q&ok[0]&~ok[1];safe=q&ok[0]&ok[1]
    return dict(n=int(q.sum()),correct=int((q&ok[0]).sum()),lost=int(lost.sum()),
        back=ok[:,lost].sum(1).tolist(),harm=(~ok[:,safe]).sum(1).tolist(),
        trueOnly=[int((lost&ok[6]&~ok[i]).sum())for i in [7,8]],falseOnly=[int((lost&ok[i]&~ok[6]).sum())for i in [7,8]])
def score(tag):
    d=R/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
    assert read(d/'early.json')['sha']==sha(d/'early.npz')
    doc=read(R/f'{tag}.json');rows=doc['rows'];n=len(rows)
    lab=np.array([z['gold']for z in rows]);gold=np.array(doc['cols'])[:,0][lab]
    e=np.load(d/'early.npz');h=np.load(d/'history.npz');s=np.load(d/'main.npz')
    a=np.load(d/'cut.npz');r=np.load(d/'live.npz');sub=r['sub']
    x=s['logits'].astype(float);T=s['tokens'][:,:,0];y=labels(x,lab);E=err(x,x[0],lab)
    assert x.shape==(14,n,15)and np.isfinite(x).all()and np.isfinite(s['kl']).all()
    m=masks(rows,y,T[0]==gold,lab)
    stages={'embed':geom6(e['h0'][0]),'h14':geom6(e['h14'][0])}
    history=h['trace']
    for j,(live,stop,att) in enumerate(history,1):
        for k,v in zip(['natural','noHistory','att','mlp'],[live,stop,stop+att,live-att]):
            stages[k+str(j)]=geom6(v)
    del history
    cut=a['interventions']
    for k,w in enumerate(cut):stages['arm'+str(k)]=geom6(w)
    stages['cleanCut']=geom6(a['native'])
    true=r['delta'][np.isin(r['blocks'],doc['windows'][0])].sum(0,dtype=float)
    i=np.arange(n);forecasts={}
    for k in [0,8,14]:
        v=e['p'+str(k)].sum(0,dtype=float)
        forecasts[str(k)]=np.stack([cos(v,true),cos(v[i^4],true),norm(v)/np.maximum(norm(true),1e-8),dot(true-v,true-v),dot(true,true)],1)
    saved=np.load(d/'scores.npz')
    H=err(saved['logits'],x[0,sub],lab[sub])
    HE={k:geom6(v) for k,v in zip(['block','plusAtt','plusMLP'],a['early'].reshape(3,len(sub),-1))}
    HE['natural']=geom6(a['native'][sub])
    A=stages['natural8'][:,0];B=stages['noHistory8'][:,0]
    tests=dict(growth=A-stages['embed'][:,0],depend=A-B,location=stages['arm2'][:,0]-stages['arm1'][:,0],
               effect=E[1]-E[2],fit=forecasts['14'][:,0]-forecasts['0'][:,0],swap=forecasts['14'][:,0]-forecasts['14'][:,1],
               rescue=E[1]-E[4],specific=E[5]-E[4])
    vals=np.stack(list(tests.values()),1);lo,hi=bounds(vals)
    test={k:dict(mean=v[:N].mean(),lo=l,hi=u,wins=int((groups(v)>0).sum())) for (k,v),l,u in zip(tests.items(),lo,hi)}
    passed=[bool(min(l)>0)for l in lo.reshape(4,2)]
    def stats(q):
        if not q.any():return None
        m1=q[sub];hx={}
        if m1.any():
            hx=dict(n=int(m1.sum()),error=H[:,m1].mean(1).tolist(),U=[v[m1,0].mean()for v in HE.values()],
                    changed=(labels(saved['logits'],lab[sub])[:,m1]!=y[0,sub[m1]]).sum(1).tolist())
        return dict(n=int(q.sum()),behavior=behavior(y==lab,q),full=behavior(T==gold,q),early=hx,
                    U={k:v[q].mean(0).tolist() for k,v in stages.items()},
                    forecast={k:[*v[q,:3].mean(0).tolist(),1-v[q,3].sum()/v[q,4].sum()]for k,v in forecasts.items()},
                    MSE=E[:,q].mean(1).tolist(),skill=(1-E[:,q].mean(1)/E[1,q].mean()).tolist(),
                    changed=(y[:,q]!=y[0,q]).sum(1).tolist(),KL=s['kl'][:,q].astype(float).mean(1).tolist())
    output=dict(passed=passed,tests=test,qual={k:stats(q)for k,q in m.items()},power=check_phase(.2,384,1,.05/12),
                masks=e['masks'].sum(1).tolist(),n=int(n),sub=len(sub),arms=read(d/'arms.json'))
    write(R/f'{tag}_metrics.json',output)
    np.savez(d/'metrics.npz',**stages,**{'mask_'+k:v for k,v in m.items()},**{'pred'+k:v for k,v in forecasts.items()},
             costs=E,tests=vals,sub=sub,HE=H,labels=lab,fullgold=gold,winners=y,subU=np.stack(list(HE.values())))
    print(tag,passed,[(k,round(v['mean'],6),round(v['lo'],6))for k,v in test.items()],flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:score(k)
