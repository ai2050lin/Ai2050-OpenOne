"""Frozen contrasts. Natural group is the bootstrap unit, matched donor pairs are merged."""
from p4713_panel import *
import json
from functools import lru_cache
pieces=['layout','desc','noun','ask','items','all']
donor=['same','lex','frame','joint','rename','relation','raw']
scales=['euclid','read','secant']
@lru_cache(None)
def samples(n):return np.random.default_rng(4713).integers(n,size=(4000,n))
def ci(x,y=None,main=False):
    x=np.asarray(x,dtype=float)
    if len(x)<2:return None
    assert x.ndim==1
    if y is None:y=np.ones_like(x)
    b=samples(len(x))
    a=.025/3 if main else .025
    assert np.min(y)>0
    return [float(x.sum()/y.sum()),*np.quantile(x[b].sum(-1)/y[b].sum(-1),[a,1-a]).tolist()]
def cen(x):return x-x.mean(-1,keepdims=True)
def grp(x):return x.reshape(G13,8,*x.shape[1:]).sum(1)
def block(x):
    return x.reshape(2,2,8,8,*x.shape[1:]).sum((1,3)).reshape(16,*x.shape[1:])
def sq(x):return (x*x).sum(-1)
def behavior(y):
    one=y['single'].reshape(G13,3,2,11).argmax(-1)
    u,v,w=one[:,:,0].T
    ok=u!=w
    steady=ok&(u==one[:,0,1])&(w==one[:,2,1])
    def m(a):
        g=np.arange(G13)
        x=a.reshape(G13,-1,11).astype(float)
        return x[g,:,u]-x[g,:,w]
    b=y['native']
    D=m(b).reshape(G13,2,2,2,2,2)
    gap=D[:,:,:,:,0,0]-D[:,:,:,:,1,0]
    neg=gap.mean((1,2))
    p=b[::4].argmax(-1).reshape(G13,2,2,2)
    n=y['name'].argmax(-1).reshape(p.shape)
    action=(n==0)*1.-(n==2)
    c=(p==u[:,None,None,None])*1.-(p==w[:,None,None,None])
    dist=m(y['dist']).reshape(G13,8,2)
    result=dict(n=int(ok.sum()),stable=int(steady.sum()),name3=np.bincount(n.ravel(),minlength=3).tolist(),
       position=ci((gap[:,0]-gap[:,1]).mean((1,2))[ok]),
       dist=ci((dist[:,:,1]-dist[:,:,0]).mean(1)[ok]),letter=ci((gap[:,:,0]-gap[:,:,1]).mean((1,2))[ok]),
       focusControl=ci((D[:,:,:,:,0,1]-D[:,:,:,:,1,1]).mean((1,2,3))[ok]),
       matched=ci((neg[:,0]-neg[:,1])[ok]),relation=ci(neg.mean(1)[ok]),
       mismatchWinner=ci((p[:,:,0]!=p[:,:,1]).mean((1,2))),
       mismatchName=ci((n[:,:,0]!=n[:,:,1]).mean((1,2))))
    for h,key in enumerate(['in','out']):
        z=p[ok,:,:,h]
        result[key]=dict(delta=ci(neg[ok,h],main=True),stable=ci(neg[steady,h]),
          nameNet=ci(action[:,:,:,h].mean((1,2)),main=True),net=ci(c[ok,:,:,h].mean((1,2)),main=True),
          nameCounts=np.bincount(n[:,:,:,h].ravel(),minlength=3).tolist(),
          winners=[int((z==q[ok,None,None]).sum())for q in [u,w]],total=int(z.size))
    result['pass']=bool(ok.sum()>=20 and all(result[h][k][1]>0 for h in ['in','out']for k in ['delta','nameNet','net']))
    return result
def score(tag):
    f=R/tag[0]
    for h in ['forecast','done']:
        for k,v in read(f/(h+'.json')).items():assert sha(f/k)==v
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    assert (f/'forecast.json').stat().st_mtime_ns<(f/'results.npz').stat().st_mtime_ns
    y=dict(np.load(f/'results.npz'));q=dict(np.load(f/'forecast.npz'))
    z=behavior(y)
    def delta(k):return cen(y[k+'H'].astype(float)-y[k+'V'])
    a=delta('orig');d=delta('swap')-a
    def geom(p,s,b):
        return dict(proj=ci(grp(p),grp(b)),R=ci(grp(2*p-s),grp(b)))
    src={}
    for j,k in enumerate(pieces):
        v=delta(k)-a
        x,n,xy=y['trace'][:,:,j,:].astype(float).transpose(2,0,1)
        src[k]=dict(K=geom(xy.sum(1),sq(x),sq(n)),A=geom((v*d).sum(-1),sq(v),sq(d)))
    for name,lst in [('outer',['items','ask']),('inner',['layout','desc','noun'])]:
        ref='all' if name=='outer' else 'items'
        v=delta(ref)-a-sum(delta(k)-a for k in lst)
        src[name]=dict(proj=ci(grp((v*d).sum(-1)),grp(sq(d))),energy=ci(grp(sq(v)),grp(sq(d))))
    for measure in ['K','A']:
        def re(j):
            if measure=='A':return sq(delta(pieces[j])-delta('swap'))
            x,n,xy=y['trace'][:,:,j,:].astype(float).transpose(2,0,1)
            return sq(x)+sq(n)-2*xy.sum(1)
        den=grp(sq(d) if measure=='A'else sq(y['trace'][:,:,0,1].astype(float)))
        src[measure+'edges']={pieces[j]+'-'+pieces[k]:ci(grp(re(k)-re(j)),den)for j,k in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(4,3),(5,4),(5,3)]}
    costs={k:sq(delta(k)-a)for k in donor+['mid','blind','noise','swap']}
    b=block(costs['mid'])
    rescue={k:dict(R=ci(b-block(e),b),vsNoise=ci(block(costs['noise']-e),b))for k,e in costs.items()}
    rescue['scale']=ci(b,block(sq(a)))
    truth=np.stack([1-block(costs[k])/b for k in donor],1)
    preds={};alld={}
    oldc=read(prev/(tag+'_causal.json'))
    fixed=np.array([oldc['rescue'][k]['R'][0]if k in donor[:4] else 0 for k in donor])
    preds['fixed']=np.broadcast_to(fixed,truth.shape)
    for h in ('0','8','14'):
        e=q['energy'+h]
        x=q['d'+h][:E].astype(float)
        dx=y['D'][:E].astype(float)
        alld[h]=ci(grp((sq(dx)-sq(dx-x)).sum(1)),grp(sq(dx).sum(1)))
        for j,metric in enumerate(scales):
            vals=block(e[j].T)
            preds[metric+h]=1-vals[:,1:]/vals[:,:1]
    diff={k:np.abs(v-truth) for k,v in preds.items()}
    errors={k:dict(mae=ci(x[:,:6].mean(1)),joint=ci(x[:,3]),raw=ci(x[:,6]),
                     chosen=ci(truth[np.arange(16),preds[k][:,:6].argmax(1)]),
                     meanR=ci(preds[k][:,:6].mean(1)),jointR=ci(preds[k][:,3])) for k,x in diff.items()}
    gains={k:ci((diff[k]-diff['secant14'])[:,:6].mean(1))for k in ['euclid14','read14','fixed']}
    gains['joint']=ci((diff['euclid14']-diff['secant14'])[:,3])
    verdict=all(v[1]>0 for v in gains.values())
    out=dict(behavior=z,source=src,rescue=rescue,metrics=errors,gains=gains,metricPass=bool(verdict),dk=alld,
             actual=truth.tolist(),pred={k:v.tolist()for k,v in preds.items()})
    write(R/(tag+'_summary.json'),out)
    print(tag,z['n'],z['pass'],np.round([z[k]['delta'][0]for k in ['in','out']],3))
    print('A',[(k,round(src[k]['A']['R'][0],3))for k in pieces])
    print('R',[(k,round(rescue[k]['R'][0],3))for k in donor+['blind']])
    print('MAE',[(k,round(v['mae'][0],3))for k,v in errors.items()if k.endswith('14')or k=='fixed'],verdict)
if __name__=='__main__':
    old.verify(R/'seal.json')
    for tag in sys.argv[1:]or MODELS:score(tag)
