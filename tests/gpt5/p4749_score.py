"""Frozen path tests plus explicitly descriptive behaviour and cross-name controls."""
from p4749_panel import *
from p4749_predict import target,center
from math import comb
from statistics import NormalDist
def e55(d):return (center(d)**2).sum(-1)/5
def interval(delta):
    d=delta.reshape(-1,4).mean(1);rng=np.random.default_rng(4749)
    samples=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
    return [float(d.mean()),*map(float,np.quantile(samples,[.025/12,1-.025/12]))]
def split(e):
    # E reduction averaged over the 24 possible restoration orders
    return np.stack([sum((e[j]-e[j|bit])/(4*comb(3,j.bit_count())) for j in range(16) if not j&bit) for bit in (1,2,4,8)])
def flags(doc):
    def tokens(r):return {r['ids'][p]for p in r['N']}
    sets=[tokens(r)for r in doc['test']]
    return np.array([not (a&(sets[i^1]|sets[i^3]))for i,a in enumerate(sets)])
def summarize(k):
    folder=R/k;d=read(R/(k+'.json'));rows=d['test'];h=len(rows)//2
    assert sha(folder/'forecast.npz')==read(folder/'prediction.json')['sha']
    data=np.load(folder/'test.npz')
    y=data['logits'].astype(float);q=y.argmax(-1)
    assert y.shape==(27,2*h,11)and np.isfinite(y).all()
    label=np.array([r['gold'] for r in rows])
    hit=q==label
    top=data['tokens'][:,:,0]==np.array(d['cols'])[label,0]
    damaged=hit[0]&~hit[1]
    hurt=hit[0]&hit[1]
    e=e55(y-y[:1]);s=split(e[1:17])
    assert np.allclose(s.sum(0),e[1]-e[16])
    f=np.load(folder/'forecast.npz');real=target(y)
    risks={key:e55(real-f[key]).mean(-1)for key in f.files}
    cal=hit[0,:h].reshape(-1,4).all(1).repeat(4)
    valid=hit[0].reshape(2,-1,4).all((0,2)).repeat(4)
    good=hit[0].reshape(2,-1,2).all((0,2)).repeat(2)
    clean=flags(d)[h:];l=np.array([len(r['N'])for r in rows[h:]])
    eq=l[np.arange(h)^1]==l[np.arange(h)^3]
    def profile(pick):
        if not pick.any():return dict(n=0)
        a=np.where(pick)[0];z=e[:,a].mean(-1)
        x={v:float(u[a].mean()) for v,u in risks.items()}
        tests={'A.full':e[1]-e[16],'A.Vbetter':e[6]-e[11],'B.single':e[9]-e[3],'B.delete':e[14]-e[8],
            **{'C.'+b:risks[b]-risks['global']for b in ('mean','length','embedding')},'D.local':risks['global']-risks['local']}
        score=dict(n=int(len(a)),E=z.tolist(),removed=(100*(1-z/z[1])).tolist(),shapley=(100*s[:,a].mean(1)/z[1]).tolist(),
            acc=hit[:,a].sum(1).tolist(),first=top[:,a].sum(1).tolist(),kl=data['kl'][:,a].mean(1).tolist(),
            recovered=(hit[:,a]&damaged[a]).sum(1).tolist(),extra=(~hit[:,a]&hurt[a]).sum(1).tolist(),
            damage=int(damaged[a].sum()),safe=int(hurt[a].sum()),risk=x,
            forecastPct={name:100*(1-r/x['mean'])for name,r in x.items()},
            distance=float(e55(f['global'][a]-f['local'][a]).mean()),
            pathPct={key:(100*(1-e55(real[a]-f[key][a]).mean(0)/e55(real[a]-f['mean'][a]).mean(0))).tolist()for key in f.files})
        if len(a)==h:
            score['tests']={name:interval(v[a])for name,v in tests.items()}
            score['pass']={c:all(m[1]>0 for name,m in score['tests'].items()if name.startswith(c))for c in 'ABCD'}
            # Paired true vs wrong by direction, four rows per pre-matched pair
            score['aliasGap']={str(i):interval(e[i+1,a]-e[i,a])for i in [17,19,21,25]}
            score['pathDelta']={str(i):interval(e[1,a]-e[1+i,a])for i in [1,2,4,8]}
            score['marginal']={str(i):interval(e[16-i,a]-e[16,a])for i in [1,2,4,8]}
            score['residualPct']={name:float(100*(1-e55(centered(real[a])-centered(f[name][a])).mean()/e55(centered(real[a])).mean()))for name in f.files}
        return score
    def centered(y):
        z=y.reshape(-1,2,2,15,11)
        return z-z.mean(1,keepdims=True)
    new=np.arange(2*h)>=h
    sets={'new':new,'seenFrame':~new}
    for name,sub in dict(qualified=valid,cal=cal,dual=good,clean=clean,cleanEq=clean&eq,strict=valid&clean,scholar=l*0+np.arange(h)%2==0,common=np.arange(h)%2==1).items():
        sets[name]=np.r_[np.zeros(h,bool),sub]
    res={name:profile(mask)for name,mask in sets.items()}
    res['validPairs']=np.where(valid[::4])[0].tolist()
    res['qualifiedNames']=np.where(good[::2])[0].tolist()
    res['audit']=[read(folder/(part+'Audit.json')) for part in ['train','test']]
    write(R/(k+'_results.json'),res)
    p=res['new']
    print(k,p['pass'],'removed',np.round(np.array(p['removed'])[[2,3,5,9,6,11,16,21,22]],2),'risk',p['forecastPct'],'qualified',len(res['validPairs']))
    return res
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:summarize(k)
