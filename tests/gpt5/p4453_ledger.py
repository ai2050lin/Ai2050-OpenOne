"""Same-token contrast measured in the saved final layer. Integer bounds for BF16 logits.
A common inverse RMS is fixed per four-prompt comparison before decomposing increments.
"""
from fractions import Fraction as F
from itertools import combinations
import numpy as np


def require(b,msg):
    if not b:raise ValueError(msg)


def compare(rows, scores, ids, pairs, matched):
    """Maximum alternating contrast over raw colour tokens. No pooling or row-wise fitting."""
    patterns=[]
    for p in pairs:
        i,j=[rows[k] for k in p['rows']]
        patterns.append(scores[i]-scores[j])
    best=None
    for l,r in combinations(range(len(pairs)),2):
        if matched and pairs[l]['length']!=pairs[r]['length']:continue
        v=patterns[l]-patterns[r]
        a,b=int(v.argmax()),int(v.argmin())
        d=float(v[a]-v[b])
        if best is None or d>best[0]:
            best=(d,l,r,a,b)
    if best is None:return None
    _,l,r,a,b=best
    keys=[k for m in (l,r) for k in pairs[m]['rows']]
    terms=[F(float(scores[rows[k],z])) for k in keys for z in (a,b)]
    d=sum(t*s for t,s in zip(terms,[1,-1,-1,1,-1,1,1,-1]))
    require(d>=0,'contrast orientation')
    return dict(items=[pairs[l]['item'],pairs[r]['item']],keys=keys,tokens=[ids[a],ids[b]],
                terms=list(map(str,terms)),interaction=str(d),floor=str(d/8))


def ledger(hidden, norm, weight, outputs, epsilon):
    """hidden = [41,4,D], prompts (A skin, A flesh, B skin, B flesh).
    Complete readout ledger in float64. Keep BF16 norm+GEMM discrepancy separate.
    """
    require(hidden.ndim==3 and hidden.shape[1]==4 and weight.shape==(2,hidden.shape[2]) and
            norm.shape==(hidden.shape[2],) and outputs.shape==(4,2),'shape')
    signs=np.array([1.,-1.,-1.,1.])
    h=hidden.astype(np.float64)
    norm=norm.astype(np.float64)
    w=weight.astype(np.float64)
    coeff=(w[0]-w[1])*norm
    inv=1/np.sqrt((h[-1]**2).mean(axis=1)+epsilon)
    mu=float(inv.mean())
    signed=h[:,0]-h[:,1]-h[:,2]+h[:,3]
    coords=signed*coeff*mu
    path=np.concatenate([coords[:1],np.diff(coords,axis=0)])
    block=path.sum(axis=1)
    common=float(coords[-1].sum())
    scale=float(((h[-1]@coeff)*(inv-mu))@signs)
    y=(outputs[:,0]-outputs[:,1]).astype(np.float64)
    target=float(y@signs)
    rounding=target-common-scale
    require(np.allclose(path.sum(axis=0),coords[-1],rtol=0,atol=1e-10)
            and abs(block.sum()+scale+rounding-target)<1e-9,'path closure')
    require(np.allclose(h[-1]@coeff*inv,
        ((h[-1]*norm*inv[:,None])@w.T)@np.array([1.,-1.]),rtol=0,atol=1e-9),'dot check')
    summary=dict(observed=target,individual_gaps=y.tolist(),by_item=[float(y[0]-y[1]),float(y[2]-y[3])],
        inv_rms=inv.tolist(),common_scale=mu,constant_scale_term=common,variable_scale_term=scale,
        numerical_remainder=rounding,by_boundary=block.tolist(),
        absolute_contributions=float(np.abs(coords[-1]).sum()),max_absolute_index=int(np.abs(coords[-1]).argmax()))
    return summary,path
