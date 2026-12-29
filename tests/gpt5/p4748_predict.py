"""Single case inference. Only reference a training fold of the same prompt."""
from p4748_sources import *
def strata(rows):return np.array([r['text'].split('\n')[-1] for r in rows])
def others(w):
    a=w.reshape(-1,4,2,w.shape[-1])
    return ((a.sum(1,keepdims=True)-a)/3).reshape(w.shape)
def kernel(tr,te,parts):
    base=0;query=0
    for x,z in parts:
        mu=x[tr].mean(0)
        def unit(a):
            v=a-mu
            return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
        a=unit(x[tr]);base+=a@a.T
        query+=unit(np.vstack((x[te],z[te])))@a.T
    G=base.astype(float)/len(parts);G.flat[::len(tr)+1]+=.6
    return np.linalg.solve(G,query.T/len(parts)).T.astype('float32')
def forecast(k):
    d=R/k;d.mkdir(exist_ok=True);assert not (d/'prediction.json').exists()
    rows=read(prev/(k+'.json'))['rows'][:N];frames=strata(rows)
    h=np.load(prev/k/'early.npz')
    emb=h['h0'][0,:N];u=h['h8'][:,:N];x=u[0];end=u[2]
    z=np.load(prev/k/'history.npz')['trace'][-1,1,:N]
    y=np.load(prior/k/'energy.npz')['changes'][::2]
    out=np.empty((5,*y.shape),np.float32);fold=np.arange(N)//8%4
    assert len({r['name'].casefold() for r in rows})==N
    counts=[]
    for frame in sorted(set(frames)):
        for f in range(4):
            tr,te=[np.flatnonzero((frames==frame)&v)for v in (fold!=f,fold==f)]
            if not len(te):continue
            assert len(tr)>0 and np.all(tr.reshape(-1,8)%8==np.arange(8))
            counts.append((frame,f,len(te),len(tr)))
            g=kernel(tr,te,[(emb,emb)])[:len(te)]
            a,b=np.split(kernel(tr,te,[(emb,emb),(x,z),(end,end)]),2)
            for j,w in enumerate(y):
                t=w[tr];m=t.mean(0);c=others(t);a0=t-m
                out[0,j,te]=m
                out[1,j,te]=g@a0+m
                out[2,j,te]=a@(c-m)+m
                out[3,j,te]=a@(t-c)
                out[4,j,te]=b@a0+m
            print(time.strftime('%T'),k,frame,f,len(te),flush=True)
    assert sum(r[2] for r in counts)==N and np.isfinite(out).all()
    np.save(d/'pred.npy',out)
    write(d/'prediction.json',dict(when=time.strftime('%F %T'),sha=sha(d/'pred.npy'),counts=counts,arms=['train','embed','common','individual','Z']))
if __name__=='__main__':
    check_write(R,16<<30)
    for k in MODELS:forecast(k)
