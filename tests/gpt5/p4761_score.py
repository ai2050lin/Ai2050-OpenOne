"""Compute paired effects, finite functional geometry, and blocked semantic rescue."""
from p4761_panel import *
from p4761_blind import fragments
names=[A[a]for a,_ in free]
def ci(x):
    x=np.asarray(x,float)
    if not len(x):return None
    x=x.reshape(len(x),-1).mean(1)
    z=np.random.default_rng(4761).choice(x,(4000,len(x))).mean(1)
    return [float(x.mean()),*np.quantile(z,[.025,.975]).tolist()]
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def dot(x,y):return (x*y).sum(-1)
def arrays(k):
    f=np.load(R/k/'phrases.npz')
    lp=f['lp'].astype(float).reshape(len(A),N,2,-1)
    m=lp[:,:,0]-lp[:,:,1]
    return f,lp,m.sum(-1),m[:,:,0]
def geometry(k):
    out={}
    for l in [0,1,4,8]:
        h=np.load(R/k/f'h{l}.npy').astype(float)
        i=np.arange(N)
        r=h[:N]-h[i^1]
        z=h[N:].reshape(N,3,2,-1)
        z=z[:,:,0]-z[:,:,1]
        if l==0:
            assert abs(r).max()==abs(z).max()==0
            continue
        y=z-z[i^1]
        for j,name in enumerate(['same','syn','foil']):
            out[f'h{l}_{name}']=dot(unit(r),unit(y[:,j]))
        out[f'h{l}_syn-foil']=out[f'h{l}_syn']-out[f'h{l}_foil']
        out[f'h{l}_syn~foil']=dot(unit(y[:,1]),unit(y[:,2]))
    return out
def switches(m):
    # Direct contrasts evaluated with the other period's target KV still damaged.
    a=lambda p,g:m[A.index('p'+p+'g'+g)]
    z=a('0','0')
    v={'damage':m[0]-z,'both':a('B','B')-z,'gap':m[0]-a('B','B'),
        'phaseI':a('B','B')-a('B','0')-a('0','B')+z}
    for p in '0KVB':
        for g in '0KVB':v[p+g]=a(p,g)-z
    for phase,f in [('p',lambda x:a(x,'0')),('g',lambda x:a('0',x)),('all',lambda x:a(x,x))]:
        v[phase+'I']=f('B')-f('K')-f('V')+z
        v[phase+'V-K']=f('V')-f('K')
    # Average restoration across every one of the eight backgrounds of the other switches.
    cube=np.stack([a(p,g)for p in '0KVB' for g in '0KVB'])
    for j,name in enumerate(['gK','gV','pK','pV']):
        off=np.arange(16)[(np.arange(16)&(1<<j))==0]
        v[name+'avg']=(cube[off+(1<<j)]-cube[off]).mean(0)
    return v
def effects(k):
    f,lp,m,first=arrays(k)
    co=geometry(k)
    take=lambda a:m[A.index(a)]
    v=switches(m)
    for label,y in [('first',first),('rest',m-first)]:
        for a,b in switches(y).items():v[label+'_'+a]=b
    for a in ['same','syn','foil','random','minusSyn','minusFoil']:v[a]=take(a)-m[1]
    for a in ['same','syn','foil']:
        for b in ['foil','random']:
            if a!=b:v[a+'-'+b]=take(a)-take(b)
    # A finite-probe slope measures sensitivity in the specified task, not a full Hessian or a decoder.
    e=np.load(R/k/'edits.npz')['basis'].astype(float)
    g=np.stack([(take('small'+u)-take('smallNeg'+u))/.2 for u in ('Syn','Foil')],1)
    y=np.stack([(take(u.lower())-take('minus'+u))/2 for u in ('Syn','Foil')],1)
    eu=dot(unit(e[0])[None],unit(e[1:3])).T
    v.update(co)
    v['slopeBetterZero']=np.mean(y*y-(g-y)**2,1)
    v['slopeSign']=np.mean(np.sign(g)==np.sign(y),1)
    v['euclidSign']=np.mean(np.sign(eu)==np.sign(y),1)
    v['signAdv']=v['slopeSign']-v['euclidSign']
    v['euclidGap']=eu[:,0]-eu[:,1]
    v['angularCorr']=dot(unit(e[1]),unit(e[2]))
    v['slopeContrast']=(g[:,0]-g[:,1])**2
    v['remainder']=v['syn-foil']-(y[:,0]-y[:,1])
    v['oddContrast']=y[:,0]-y[:,1]
    v['slopeDeltaSign']=(np.sign(g[:,0]-g[:,1])==np.sign(y[:,0]-y[:,1])).astype(float)
    v['endpointDeltaSign']=(np.sign(g[:,0]-g[:,1])==np.sign(v['syn-foil'])).astype(float)
    v['endCov']=np.mean(y*g,1)
    return v,g,y,eu
def section(k,fam):
    v,g,y,eu=effects(k)
    if not len(fam):return None
    ids=np.asarray(fam)[:,None]*2+np.arange(2)
    c={key:ci(z[ids])for key,z in v.items()}
    z=1-((g[ids]-y[ids])**2).sum()/(y[ids]**2).sum()
    return dict(n=len(fam),ci=c,slope_R0=float(z),specific=all(c[a][1]>0 for a in ['damage','syn','syn-foil','syn-random']),
        local=all(c[a][1]>0 for a in ['slopeBetterZero','signAdv']))
if __name__=='__main__':
    out={}
    for k in MODELS:
        out[k]=dict(new=section(k,range(32)),old=section(k,range(32,48)))
        print(k,{z:np.round(out[k]['new']['ci'][z],3)for z in 'damage B0 0B BB syn-foil'.split()})
    write(R/'score.json',out)
