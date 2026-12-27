"""No item labels or test interventions in the predictors. Forecast raw differences before B14."""
from p4688_panel import *
KIND=['W','G','Y','on','change','low','high','g14','g20','g26','g32','w14','w20','w26','w32']
LEVELS=[0,4,8,14]
def center(a):
    x=a.astype(float)
    return x-x.mean(-1,keepdims=True)
def truth(d):
    z=dict(np.load(d/'arms.npz'))
    w=np.load(d/'direct.npy').astype(float).sum(2)
    g=(z['high']-z['low'])/.2
    return center(np.stack([w[14:].sum(0),g,z['base'],z['on'],(z['onhigh']-z['onlow'])/.2-g,z['low'],z['high'],
        *[(z[f'w{j}h']-z[f'w{j}l'])/.2 for j in range(4)],
        *[w[a:b].sum(0)for a,b in [(14,20),(20,26),(26,32),(32,40)]]],1))
def predict(train,dest):
    assert not (dest/'arms.npz').exists()
    full=truth(train)
    used=np.flatnonzero(np.arange(len(full))%12<4)
    y=full[used]
    n=len(used)
    m=len(np.load(dest/'f0.npy',mmap_mode='r'))
    def avg(x):
        return np.stack([x[:n][j::2].mean(0)for j in (0,1)])[np.arange(n+m)%2]
    mu=avg(y)
    result={'base':mu[n:]}
    weight={}
    for k in LEVELS:
        u=np.load(train/f'f{k}.npy',mmap_mode='r')
        v=np.load(dest/f'f{k}.npy',mmap_mode='r')
        grams=[]
        for slot in range(u.shape[1]):
            x=np.concatenate([u[used,slot],v[:,slot]]).astype(np.float64)
            x-=avg(x)
            mag=np.linalg.norm(x,axis=-1,keepdims=True)
            if mag[:n].max()<1e-8:continue
            x/=np.maximum(mag,1e-8)
            grams.append(x@x[:n].T)
        M=np.mean(grams,axis=0)
        M=.75*M+.25*M*M
        w=np.linalg.solve(M[:n]+np.eye(n)*.4,M[n:].T).T
        result[str(k)]=mu[n:]+(w@(y-mu[:n]).reshape(n,-1)).reshape(m,len(KIND),11)
        weight[str(k)]=w
    assert all(np.isfinite(a).all()for a in result.values())
    path=dest/'forecast.npz'
    assert not path.exists()
    np.savez(path,**result)
    np.savez(dest/'weights.npz',**weight)
    write(dest/'lock.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),train=sha(train/'done.json'),
        features={k:sha(dest/f'f{k}.npy')for k in LEVELS},weights=sha(dest/'weights.npz'),targets=KIND))
