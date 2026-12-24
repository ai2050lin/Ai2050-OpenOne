"""Exploratory post-seal algebra diagnostics (no changes to predictions)."""
from p4603_forecast import *
def diagnostics():
    doc=material62();d=sealed63('grad1')
    seal=jsonread(E/'seal.json')
    x=np.load(E/'pred.npz');q=np.load(E/'plan.npz');H=np.load(E/'fold.npz')['hs8']
    K=np.load(d/'grams.npz')['K'].astype(float)[:,receivers][:,:,use]
    n=len(K)
    K=np.stack([K,K[:,[1,0,3,2]][:,:,swap]],1)
    cr=q['coef'].copy();cr[:,:,1]=cr[:,:,1,swap]
    # Predict products together before combining with the known teaching coefficients.
    local=J(x['gradient']);a=J(x['hs8_realD'])-local;b=J(x['hs8_realA'])-local
    ab=J(x['hs8'])-local-a-b
    united=J(np.einsum('isrt,aist->aisr',(H@K.reshape(n*2,-1)).reshape(n,2,4,8),cr))
    cols=np.stack([a,b,ab],-1)
    res={}
    for g in [85,98]:
        f=Families(doc['pairs'],g)
        res[str(g)]={}
        for j,k in enumerate(methods):
            X=cols[j];cov=np.array([[f.avg(X[:,:,l]*X[:,:,m]) for m in range(3)] for l in range(3)])
            need(abs(cov.sum()-f.avg((local[j]-J(x['hs8'][j]))**2))<1e-6,'errors')
            res[str(g)][k]=dict(matrix=cov.tolist(),factorized=float(cov.sum()),united=f.avg((united[j]-local[j])**2),
                zero=f.avg(local[j]**2),direct=f.avg((J(x['hs8_direct'][j])-local[j])**2))
    save(E/'diagnostics.json',res)
def paths(tag):
    d=valid63(tag);p=jsonread(d.parent/'offline_plan.json')
    check(E/'path.md',p['design']['path']);check(E/'seal.json',p['design']['seal'])
    a=np.load(d/'paths.npz')
    parts=J(a['parts'].swapaxes(-1,-2).astype(float))
    doc=material62();res={}
    for g in [85,98]:
        f=Families(doc['pairs'],g)
        def avg(y):return np.mean([y[i].mean(axis=0)for i in f.idx],axis=0)
        o={}
        for k in ['name','context']:
            b=avg(a[k].astype(float).mean(1))[:6,:6]
            share=b.sum(1)/b.sum()
            o[k]=dict(gram=b.tolist(),power=(np.diag(b)/b.sum()).tolist(),share=share.tolist(),byBlock=(share/[6,6,6,6,8,8]).tolist())
        for k,x in zip(methods,parts):
            total=x.sum(-1)
            o[k]=dict(mean=avg(x.mean(1)).tolist(),share=(avg((total[...,None]*x).mean(1))/f.avg(total**2)).tolist(),
                mseAfterRemoval=(avg((x**2).mean(1))/f.avg(total**2)).tolist())
        res[str(g)]=o
    save(E/'path-report.json',res)
if __name__=='__main__':
    if sys.argv[-1]=='diagnostics':diagnostics()
    else:paths(sys.argv[-1])
