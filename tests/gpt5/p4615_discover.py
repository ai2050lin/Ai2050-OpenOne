from p4609_panel import *
import numpy as np
T=P/'p4615'
d=T/'trace1'
check_write(T,1<<25)
assert not (T/'locked.json').exists()
for n,h in read(d/'done.json').items():assert sha(d/n)==h,n
rr=read(P/'p4612/test1/rows.json')
ids=[i for i,r in enumerate(rr)if r['pair']<12 and r['form']==0 and r['template']==0]
assert len(ids)==24
rng=np.random.default_rng(4615)
data=np.load(d/'trace.npz')
G={}
for j in range(8,20):
    v=data[str(j)][ids].astype(float)
    X=np.sqrt(v[:,1]/v[:,1].sum(1,keepdims=True))
    diag=(X**2).sum(0)
    w=np.ones(len(diag))
    for _ in range(10):
        w=X.T@(X@w)-diag*w
        w/=np.linalg.norm(w)
    k=128 if j<14 else 2
    top=np.argsort(-w,kind='stable')[:k]
    mag=(v[:,2]**2).mean(0)**.5
    dist=np.log(mag+1e-20)
    other=np.setdiff1d(np.arange(len(w)),top)
    rand=rng.choice(other,k,replace=False)
    active=[]
    for a in top[np.argsort(-mag[top])]:
        b=other[np.argmin(abs(dist[other]-dist[a]))]
        active.append(int(b))
        other=other[other!=b]
    ratio=np.linalg.norm(mag[active])/np.linalg.norm(mag[top])
    G[str(j)]=dict(candidate=top.tolist(),active=active,random=rand.tolist(),ratio=float(ratio),strength=w[top].tolist())
    print(j,top[:5],round(ratio,4))
write(T/'groups.json',G)
write(T/'locked.json',dict(time=time.strftime('%F %T'),train=ids,hashes={str(f.relative_to(ROOT)):sha(f)for f in [d/'done.json',T/'groups.json',T/'protocol.md',T/'groups.md',Path(__file__)]}))
