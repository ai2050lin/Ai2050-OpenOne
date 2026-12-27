"""Development frame 0 only. Test arguments are paths to features and the label-free donor index."""
from p4687_panel import *
def centered(x):
    x=x.astype('float64')
    return x-x.mean(-1,keepdims=True)
def outputs(z):
    g=lambda key: centered(z[key+'1']-z[key+'0'])
    return np.stack([g('000'),g('110')-g('000'),g('001')-g('000'),centered(z['0001'])],1)
def predict(train,dest,rec,other):
    assert not (dest/'arms.npz').exists()
    result={}
    z=np.load(train/'arms.npz')
    a,b=z['rec'],z['donor']
    use=np.flatnonzero((a%4<2)&(a!=b))
    y=outputs(z)[use]
    j=np.r_[a[use],rec]
    n=len(y)
    def avg(x):
        return np.stack([x[:n][j[:n]%2==k].mean(0)for k in [0,1]])[j%2]
    mu=avg(y)
    result['base']=mu[n:]
    for k in [0,8,14]:
        u,v=np.load(train/f'f{k}.npy'),np.load(dest/f'f{k}.npy')
        X=np.concatenate([u[a[use]],v[rec]])
        W=np.concatenate([u[b[use]],v[other]])
        def kernel(x):
            x=x.astype('float64')
            x-=avg(x)
            x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
            return np.mean([q@q[:n].T for q in x.transpose(1,0,2)],0)
        A=kernel(X)
        C=kernel(W)
        J=.3*A+.3*C+.2*kernel(X-W)+.2*A*C
        final=mu[n:].copy()
        for i,m in enumerate([A,J,J,A]):
            weights=np.linalg.solve(m[:n]+.4*np.eye(n),y[:,i]-mu[:n,i])
            final[:,i]+=m[n:]@weights
        result[str(k)]=final
    assert all(np.isfinite(v).all()for v in result.values())
    path=dest/'forecast.npz'
    assert not path.exists()
    np.savez(path,**result)
    write(dest/'locked.json',dict(time=time.strftime('%F %T'),digest=sha(path),code=sha(Path(__file__)),train=sha(train/'done.json'),
        features={k:sha(dest/k)for k in ['f0.npy','f8.npy','f14.npy']},targets=['selfEffect','prefixInteraction','queryInteraction','opScores']))
