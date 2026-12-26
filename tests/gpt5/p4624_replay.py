from p4624_base import *
def main():
    check_write(Z,1<<22)
    # Reconstruct primary predictions via primal feature normalization and Cholesky.
    f=np.load(Z/'forecast.npz')
    assert sha(Z/'forecast.npz')==read(Z/'locked.json')['file']
    idx=read(Z/'design.json')['ids']
    w=np.load(Z/'capture1/inputs.npy',mmap_mode='r')
    train=[j for i in idx[:16]for j in [*range(768+i*8,776+i*8),*range(16*i,16*i+4)]]
    test=[j for i in idx[16:]for j in range(16*i,16*i+16)]
    assert not set(test)&set(train)
    x=w[2,train+test].astype('d')
    u=x/np.sqrt((x*x).sum(-1,keepdims=True)*3)
    k=u.reshape(len(x),-1)@u[:192].reshape(192,-1).T
    c=(k+k*k)/2
    mat=c[::2]-c[1::2]
    K=mat[:,::2]-mat[:,1::2]
    L=np.linalg.cholesky(K[:96]+np.eye(96)*np.diag(K[:96]).mean()*.1)
    weights=np.linalg.solve(L.T,np.linalg.solve(L,K[96:].T)).T
    err=float(abs(weights-f['hs14']).max())
    assert err<1e-8
    d=np.load(done('probe1')/'probe.npz')
    assert list(d['ids'])==idx[16:]
    scores=read(Z/'scores.json')
    metrics={}
    for name,sl in [('prefix',slice(9)),('query',slice(9,None))]:
        target=d['grad'].reshape(256,2,15,-1)[:,:,sl].astype('d')
        real=target[:,0]-target[:,1]
        pred=(weights@f['basis'][:,sl].reshape(96,-1)).reshape(real.shape)
        gain=float(1-((real-pred)**2).sum()/(real**2).sum())
        assert abs(gain-scores['forecast'][name]['all']['gain']['hs14'])<1.e-5
        metrics[name]=gain
    write(Z/'replay.json',dict(coefficientError=err,gain=metrics))
    print(metrics,err)
if __name__=='__main__':main()