"""Post hoc energy budget. Orthogonal four-cell analysis of already sealed predictions only."""
from p4758_score import *
def partition(k,j):
    d=R/k;f=np.load(d/f'forecast{j}.npz')
    W=f['W'].astype(float)
    y=f['truth'][test].astype(float)@W.T
    ix=np.arange(len(y))
    target=(y-y[ix^1]-y[ix^2]+y[ix^3])/4
    energy=(target*target).sum()
    def decomp(v):
        x=v[test].astype(float)@W.T
        levels=np.stack([(x+a*x[ix^1]+b*x[ix^2]+a*b*x[ix^3])/4 for a,b in [(1,1),(1,-1),(-1,1),(-1,-1)]])
        assert np.max(abs(levels.sum(0)-x))<1.e-7
        sums=np.sum(levels**2,(1,2))
        assert np.isclose(sums.sum(),(x*x).sum())
        gain=lambda a:float(1-np.sum((target-a)**2)/energy)
        out=dict(relative=(sums/energy).tolist(),total=float(sums.sum()/energy),direct=gain(x),projected=gain(levels[3]))
        if sums.sum()/energy>1e-12:out['percent']=(sums/sums.sum()).tolist()
        assert abs(out['projected']-out['direct']-sum(out['relative'][:3]))<1e-6
        return out
    return {n:decomp(v)for n,v in zip(['hs0','hs8','hs14','receiver'],f['y'])}
if __name__=='__main__':
    for k in MODELS:
        doc=read(R/f'{k}.json');result={j:partition(k,j)for j in doc['layers']}
        for j,q in result.items():
            print(k,j,[(n,round(v['direct'],5),round(v['projected'],5),round(v.get('percent',[0]*4)[3],4))for n,v in q.items()])
        write(R/f'{k}_parts.json',result)
