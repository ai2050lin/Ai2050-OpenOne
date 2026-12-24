"""Exploratory, exact paired decomposition on already disclosed intervention outcomes."""
from p4609_panel import *
import numpy as np
B=P/'p4610'
def run():
    check_write(B,1<<20)
    v=read(B/'results.json')
    out={}
    ids=np.random.default_rng(4610).integers(0,32,(8000,32))
    for k in ['index','entry']:
        out[k]={}
        for arm,w in v[k].items():
            x=np.asarray(w['effect'])
            e=x-np.asarray(v[k]['base']['effect'])
            assert e.shape==(32,2,2)
            c=e.mean(axis=1)
            d=(e[:,0]-e[:,1])/2
            z=c*c+d*d
            np.testing.assert_allclose(z.mean(),w['response_rms']**2,atol=1e-12)
            a=x[:,0,0]-x[:,1,0]
            b=x[:,1,1]-x[:,0,1]
            gap=(a+b)/2
            out[k][arm]=dict(mean_gap=gap.mean(),ci=np.quantile(gap[ids].mean(1),[.025,.975]).tolist(),
                both_positive=int(((a>0)&(b>0)).sum()),rms_common=np.sqrt((c*c).mean()),
                rms_differential=np.sqrt((d*d).mean()),common_fraction=float((c*c).mean()/z.mean())if z.any()else None)
    Z=np.load(B/'common1/glm.npz')['start'][:,:-1]
    assert Z.shape==(40,2476,3) and np.isfinite(Z).all()
    bank=read(B/'joint.json')['joint']
    pool=read(B/'common1/pool.json')
    assert {tuple(x[:2]) for x in pool['ids'][:-1]}=={(151331,151333)}
    groups={'all':range(2476),'eligible':[i for r in bank for i in r['indices']]}
    for label,idx in groups.items():
        m=np.median(Z[:,idx],axis=1)
        print(label,len(idx),m.argmax(0),m.max(0),m[[6,19]])
        out['glm_'+label]=dict(rows=len(idx),median=m.tolist(),peak=m.argmax(0).tolist())
    write(B/'contrast.json',out)
    for k,q in out.items():
        for name in ['base','ko','single','triple','borrow']:
            if name in q:print(k,name,q[name])
if __name__=='__main__':run()
