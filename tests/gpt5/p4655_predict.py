"""Embeddings only, role-separated. Forecast before test or forward intervention."""
from p4655_panel import *
from p4653_geometry import bootstrap,normalized
methods=['mean','frame','form','embed','product']
def loadcal(tag):
    p=B/(tag[0]+'1')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    return np.load(p/'cal.npz')
def labels(y,D):
    c=np.delete(y,1,-1)-y[...,1,None]
    return np.concatenate([normalized(D),c,c.max(-1,keepdims=True)],-1)
def predict(tag):
    z=loadcal(tag)
    rr=read(B/(tag+'.json'))
    q=read(O53/'qualification.json');ii=z['ii'];tt=np.array([o['a']for o in q['dirs']])
    assert not set(ii)&set(tt) and len(set(tt))==38
    # Only unchanged static input rows from prior screen. Spans verified by panel.
    inp=np.load(O53/(tag[0]+'1/h0.npy'))[:-2,0].reshape(139,3,2,-1)[:,0,0].astype(float)
    v=normalized(inp-inp[ii].mean(0))
    parts=[r['ids'][r['start']:r['end']]for r in rr[::8]]
    vocab=sorted(set(sum(parts,[])))
    f=np.concatenate([normalized(np.array([[r.count(k)for k in vocab]for r in parts],float)),
        np.array([[r[0]==k for k in vocab]for r in parts],float),np.eye(max(map(len,parts)))[np.array(list(map(len,parts)))-1]],axis=1)
    f=normalized(f)
    T=len(ii)*len(train)
    whom=np.r_[np.repeat(ii,len(train)),np.repeat(tt,len(test))]
    pattern=np.r_[np.tile(train,len(ii)),np.tile(test,len(tt))]
    bits=((pattern[:,None]>>np.array([2,1,0]))%2)*2.-1
    L=bits@bits.T/3.
    F=f[whom]@f[whom].T
    A=v[whom]@v[whom].T
    ans=labels(z['y'].astype(float),z['D'].astype(float)).reshape(T,-1)
    kernels=[np.zeros_like(L),L,F+L+F*L,A+L,A+L+A*L]
    out={'tt':tt}
    for k,H in zip(methods,kernels):
        W=np.linalg.solve(H[:T,:T]+np.eye(T)*.5,H[T:,:T].T).T
        W+=(1-W.sum(1,keepdims=True))/T
        p=(W@ans).reshape(len(tt),len(test),-1)
        assert np.isfinite(p).all()
        out[k]=p.astype('f')
    path=B/(tag+'_pred.npz')
    np.savez(path,**out)
    return [path,B/(tag[0]+'1/done.json'),O53/(tag[0]+'1/h0.npy')]
if __name__=='__main__':
    check_write(B,50<<20)
    assert not (B/'prediction.json').exists() and not (B/'q2').exists()
    files=[B/'seal.json',B/'design.md',Path(__file__)]
    for t in tags:files+=predict(t)
    write(B/'prediction.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    print(time.strftime('%F %T'),sha(B/'prediction.json'))
