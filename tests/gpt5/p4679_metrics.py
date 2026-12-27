"""Paired, group-level tests. One judgment per 2-object cluster or material set."""
from p4679_panel import *
from math import comb
from functools import lru_cache
from itertools import product

panel=read(B/'panel.json')
names=[(j,o,n) for j,o in enumerate(panel['test']) for n in o['names']]
n=len(names)*8
ix=np.arange(n)
alt=ix^3
inn=ix%2
groups=np.repeat([o['group'] for j,o,name in names],8)
language=np.where(ix>=96*8,2,ix//8%2)
y=np.repeat([[o['outer'],o['inner']] for j,o,name in names],8,axis=0)
truth=y[ix,inn]
other=truth[alt]
diff=truth!=other
def col(v):return v-v.mean(-1,keepdims=True)
def margin(v):return v[ix,truth]-v[ix,other]
def pair(v):return (v+v[alt])/2
def boundary(z):
    a=np.sort(z,axis=-1)
    return a[:,-1]-a[:,-2]
def unit(v):return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-12)
@lru_cache(None)
def weights(g):
    return np.vstack([np.ones(g),np.random.default_rng(4679).multinomial(g,np.ones(g)/g,10000)])
def out(x):
    x=x[np.isfinite(x)]
    return np.r_[x[0],np.quantile(x,[.025,.975])].tolist() if len(x) else None
def tally(v,mask):
    r=groups[mask]
    l=np.unique(r)
    return weights(len(l))@np.stack([v[mask][r==g].sum(0) for g in l])
def stat(v,m,den=None):
    if not m.any():return None
    d=np.ones(n) if den is None else den
    a=tally(np.stack([v,d],1),m)
    return out(a[:,0]/a[:,1])
def shap(a,p):
    vals=[margin(a[p+f'{k:03b}']) for k in range(8)]
    r={}
    for name,bit in [('P',4),('V',2),('M',1)]:
        r[name]=sum((vals[j+bit]-vals[j])/(3*comb(2,j.bit_count())) for j in range(8) if not j&bit)
    assert np.max(abs(sum(r.values())-(vals[7]-vals[0])))<1e-5
    return r

def data(tag):
    d=B/tag[0]
    for stage in (d,B/(tag[0]+'t')):
        for f,h in read(stage/'done.json').items():assert sha(stage/f)==h,f
        assert read(stage/'plan.json')['seal']==sha(B/'seal.json')
    z=np.load(d/'scores.npy').astype(float)
    rows=read(B/f'{tag}_test.json')
    anon=z[n:].reshape(-1,8,11)[[r['end']-r['start']-1 for r in rows[:n]],ix%8]
    a={k:v.astype(float) for k,v in np.load(d/'arms.npz').items()}
    p={}
    for k in [0,8,14,20]:
        file=d/f'forecast{k}.npz'
        assert sha(file)==read(d/f'forecast{k}.json')['digest']
        p.update({j+str(k):v.astype(float) for j,v in np.load(file).items()})
    p['mean']=np.broadcast_to(np.load(B/(tag[0]+'t')/'target.npy').mean(0),(n,111))
    vec=np.load(U/(tag[0]+'t')/'operations.npz')['direct'].astype(float)
    def projections(folder,size):
        h=np.load(folder/'last.npy',mmap_mode='r')
        return np.stack([v[:size]@vec/(vec@vec) for v in h])
    train=projections(B/(tag[0]+'t'),768)
    test=projections(d,n)
    return z[:n],anon,a,p,test,train.mean(1),rows

def individual(x):
    v=col(x.copy())
    for j in range(3):
        m=language==j
        h=v[m].reshape(-1,8,11)
        v[m]=(h-h.mean(0)).reshape(-1,11)
    return v
def pred_scores(p,z,a,m):
    actual=individual(a['d2']-z)
    sq=lambda x:(x*x).sum(-1)
    den=sq(actual)
    err={}
    rawden=sq(col(z))
    result={}
    for name,fit in p.items():
        dose=fit[:,12:].reshape(n,9,11)
        base=dose[:,4]
        err[name]=sq(actual-individual(dose[:,6]-base))
        gap=abs(boundary(base)-boundary(z))
        result[name]=dict(indiv=stat(den-err[name],m,den),R=stat(rawden-sq(col(base-z)),m,rawden),
          initial=stat(base.argmax(1)==z.argmax(1),m),gap=stat(gap,m),
          switchSign=stat((fit[:,0]>0)==(inn==0),m))
    for k in ['joint0','bag20']:
        result['joint20']['gain_'+k]=stat(err[k]-err['joint20'],m,den)
    return result

def dose_analysis(a,p,z,mask):
    allz=np.stack([a['d'+str(k)] for k in range(-4,5)],1)
    pred=p['joint20']
    phat=pred[:,12:].reshape(n,9,11)
    sign=np.where(pred[:,0]>0,1,-1)
    loc=4+sign[:,None]*np.arange(5)
    wins=allz[ix[:,None],loc].argmax(-1)
    goal=pred[:,1:12].argmax(-1)
    def first(hit):
        return np.where(hit.any(1),hit.argmax(1),5)
    need=first(phat[ix[:,None],loc].argmax(-1)==goal[:,None])
    obs=first(wins==other[:,None])
    ok=z.argmax(1)==truth
    eligible=mask&ok&diff
    protect=mask&ok&~diff
    schemes={'fixed':np.broadcast_to(np.arange(5),(n,5)),
        'adaptive':np.clip(np.floor(need.clip(0,4)[:,None]*np.array([0,.5,1,1.5,2,4])+.5),0,4).astype(int)}
    result=dict(N=int(eligible.sum()),S=int(protect.sum()),
        first=np.bincount(obs[eligible],minlength=6).tolist(),
        estimate=np.bincount(need[eligible],minlength=6).tolist(),
        match=stat(need==obs,eligible),reachable=stat(need==obs,eligible&(obs<5)),
        target=stat(goal==other,eligible),direction=stat(sign==1-2*inn,eligible),
        confusion=np.bincount((obs*6+need)[eligible],minlength=36).reshape(6,6).tolist())
    curves={}
    for key,steps in schemes.items():
        take=wins[ix[:,None],steps]
        r=(take==other[:,None])&eligible[:,None]
        h=(take!=truth[:,None])&protect[:,None]
        result[key]=dict(success=r.sum(0).tolist(),damage=h.sum(0).tolist())
        v=tally(np.column_stack([r,h,eligible,protect]).astype(float),mask)
        k=steps.shape[1]
        with np.errstate(invalid='ignore',divide='ignore'):
            curves[key]=v[:,:k]/v[:,[-2]],v[:,k:2*k]/v[:,[-1]]
    common=.8*np.minimum(*(u.max(1) for u,v in curves.values()))
    matched={}
    for key,(u,v) in curves.items():
        r=np.arange(len(u))
        j=(u>=common[:,None]).argmax(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            w=(common-u[r,j-1])/(u[r,j]-u[r,j-1])
            b=(1-w)*v[r,j-1]+w*v[r,j]
        b[~(common>0)]=np.nan
        matched[key]=b
        if common[0]>0:result[key].update(upper=int(j[0]),weight=float(w[0]),matched=out(b))
    if common[0]>0:
        gain=matched['fixed']-matched['adaptive']
        result.update(equal=float(common[0]),saving=out(gain),valid_boot=int(np.isfinite(gain[1:]).sum()))
    return result,need,obs

def calc(tag):
    z,anon,a,p,tr,base,rows=data(tag)
    ok=z.argmax(1)==truth
    un=anon.argmax(1)==truth
    site=np.load(B/tag[0]/'site.npz')
    sig=(tr-base[:,None])*(2*inn-1)
    hit=sig>0
    D={k:pair(margin(v)) for k,v in dict(natural=z,**a).items()}
    extras={'interaction':D['natural']-D['E000']-D['L000']+D['both']}
    for w in 'EL':
        extras.update({w+k:v for k,v in shap(a,w).items()})
        extras[w+'loss']=D['natural']-D[w+'000']
        extras[w+'recover']=D[w+'save']-D[w+'random']
        for k in ['gate','up','110']:
            extras[w+k+'loss']=D['natural']-D[w+k]
    result={}
    for kind,part in [('real',groups<24),('material',groups>=24)]:
        for name,mm in [('both',ix>=0),('verb',ix%8<4),('ordinal',ix%8>=4)]:
            m=mm&part
            good=np.repeat((ok|~mm).reshape(-1,8).all(1)&~(un|~mm).reshape(-1,8).all(1),8)&diff&m
            e=diff&m
            r=dict(rows=int(m.sum()),diff=int(e.sum()),correct=int(ok[e].sum()),unknown=int(un[e].sum()),
                 qualified=len(np.unique(ix[good]//8)),strong_groups=len(np.unique(groups[good])),
                 roleGain=stat(hit[20].astype(float)-hit[14],m),
                 role={str(k):[stat(hit[k],m),stat(hit[k],m&(ix%4<2)),stat(hit[k],m&(ix%4>=2)),
                    stat((tr[k]-tr[k,alt])*(2*inn-1)>0,m),stat((tr[k]-tr[k,alt])*(2*inn-1),m)] for k in [0,8,14,16,18,19,20,24,28]},
                 D={k:stat(v,e) for k,v in {**D,**extras}.items() if not k.startswith('d')},
                 pred=pred_scores(p,z,a,m))
            r['dose'],need,obs=dose_analysis(a,p,z,m)
            r['slots']={}
            for k in [14,15,16,17,18,19,24,25,26,27]:
                x=site['slots'+str(k)].mean(1)
                role=ix//2%2
                v=x[ix,role]-x[ix,1-role]
                r['slots'][str(k)]=stat(v,m)
            if kind=='material':
                reverse=np.zeros(n,bool)
                reverse[part]=np.tile(np.all(ok[part].reshape(12,4,8)[:,:2],1)[:,None,:],(1,4,1)).ravel()
                r['reverse_both']=int(reverse[e].sum()//2)
            result[kind+'_'+name]=r
    write(B/f'{tag}_metrics.json',result)
    with open(B/f'{tag}_rows.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','text','outer','inner','winner','predicted','pred_first_halfsteps','true_first_halfsteps','proj14','proj20','proj24','proj28',*D])
        for j in range(n):
            w.writerow([j,rows[j]['text'],*map(colors.__getitem__,y[j]),colors[z[j].argmax()],
             colors[p['joint20'][j,56:67].argmax()],need[j],obs[j],*tr[[14,20,24,28],j],*[v[j] for v in D.values()]])
    np.savez(B/f'{tag}_trace.npz',projection=tr,threshold=base)
if __name__=='__main__':
    for model in sys.argv[1:] or models:calc(model)
