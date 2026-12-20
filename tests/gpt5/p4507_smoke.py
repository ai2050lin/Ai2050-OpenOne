"""In-memory engineering fixtures. No model, production data, network or result writes."""
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import p4507_verify as audit
from p4507_verify import probe,forecast,identity
from types import SimpleNamespace
def main():
    rng=np.random.default_rng(4507);n=1360
    rows=[dict(case_id='fixture'+str(i),noun='test',genus=str((i//8)%85),family=str(((i//8)%85)%44))
          for i in range(376+1360)]
    q=dict(cases=rows,design=dict(colors=list(map(str,range(11)))))
    mock={};h=probe.D
    m=rng.normal(size=(n,32,11)).astype('f')
    mock[h/'scores.npz']=dict(native=m,tail32=m*1.15)
    u=rng.integers(15900,16110,size=(n,32),dtype='uint16')
    post=u.copy()
    for j in [0,16]:
        post[:,j+4]=u[:,j+1];post[:,j+5]=u[:,j]
    mock[h/'unit.npy']=u
    mock[h/'swap.npz']=dict(fp=u,fp_after=post,after=post,native=rng.uniform(.8,1,(n,24,2)),tail32=rng.uniform(.8,1,(n,24,2)))
    for l in (28,30):mock[h/f'head{l}.npy']=rng.integers(15500,16120,size=(n,4,256),dtype='uint16')
    x=rng.normal(size=(n,7));K=x@x.T
    def matrices(q,log):
        for k in forecast.METHODS:yield k,K
    with ExitStack() as ct:
        ct.enter_context(patch.object(np,'load',side_effect=lambda path:mock[path]))
        ct.enter_context(patch.object(probe,'verify_sources',return_value={'fixture':0}))
        ct.enter_context(patch.object(audit,'read',side_effect=lambda path:mock[path]))
        ct.enter_context(patch.object(audit,'lines',side_effect=lambda d:mock[d/'rows']))
        ct.enter_context(patch.object(forecast,'kernels',matrices))
        ct.enter_context(patch.object(identity.jt,'rowsets',return_value=np.arange(85)<21))
        mock[forecast.D/'oof.npz']=forecast.predict(q,lambda *a:None)
        for mod in [probe,forecast,identity]:
            rep,tab,summary=mod.score(q,None,False)
            mock[mod.D/'conclusion.json']=rep;mock[mod.D/'rows']=tab
            for data in [tab,summary]:
                assert len(data) and all(list(d)==list(data[0]) for d in data)
            print('in-memory schema',mod.ROOT.name,len(tab),len(summary),flush=True)
        print('in-memory reduction consistency',audit.independent(),audit.others(),flush=True)
if __name__=='__main__':main()
