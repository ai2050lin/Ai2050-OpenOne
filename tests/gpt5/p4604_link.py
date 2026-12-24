"""Descriptive relationship among B7 association, V, observed selectivity. No model fitting."""
from p4604_predict import *
def link():
    doc,panel=get64();sel,pairs,Z=groups64()
    d=valid('grad2')
    z=np.load(d/'held.npz')
    v=z['V'].astype(float);m=z['M'].astype(float)
    lin=lambda x:(unit(x[:,:,0]-x[:,:,2])*unit(x[:,:,1]-x[:,:,3])).sum(-1)
    l=lin(v);l1=lin(m)
    w=np.load(O/'weights.npz')['cos'][sel,1]
    byGroup={}
    data=np.load(O/'relative.npz')
    F=data['delta']
    gaps=(F[...,4]+F[...,13]-F[...,10]-F[...,15])/2
    alias=(F[...,4]+F[...,13])/2
    wrong=(F[...,10]+F[...,15])/2
    for g in [85,98]:
        f=Families(pairs,g)
        s=dict(armOrder=arm,alignmentV=l[f.on].mean(0).tolist(),alignmentM=l1[f.on].mean(0).tolist())
        for c in (0,1):
            j=gaps[c,1]-gaps[c,0]
            own=alias[c,1]-alias[c,0]
            other=wrong[c,1]-wrong[c,0]
            s[str(c)]=dict(target=f.test(own),neighbor=f.test(other),vCorrelation=float(np.corrcoef(f.f(l[:,1]-l[:,0]),f.f(j))[0,1]),
                 hs8Correlation=float(np.corrcoef(f.f(w[:,1]-w[:,0]),f.f(j))[0,1]),
                 jointGain=int(((own>0)&(j>0))[f.on].sum()))
        s['acrossColors']=float(np.corrcoef(f.f(gaps[0,1]-gaps[0,0]),f.f(gaps[1,1]-gaps[1,0]))[0,1])
        s['bothOwnAndGap']=int((((alias[:,1]-alias[:,0])>0)&((gaps[:,1]-gaps[:,0])>0)).all(0)[f.on].sum())
        byGroup[str(g)]=s
    save(O/'links.json',byGroup)
if __name__=='__main__':link()
