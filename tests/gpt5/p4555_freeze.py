"""Choose heads on the 75 development pairs prior to any main analysis; no color labels."""
from p4555_base import *
def weights(items):
    c=Counter(r['genus']for r in items)
    return np.array([1./len(c)/c[v['genus']]for v in items])
def run(d,store):
    a=panel();n=a['idx'][0]
    dev=a['recs'][:n]
    require(all(v['part']=='dev'for v in dev),'selector')
    z=field('survey')['head'][:n].astype(float)
    w=weights(dev)
    # Embedding-baseline subtraction is a common constant in the head ranking.
    score=np.einsum('i,irlj->lj',w,z[...,1,1])/2
    energy=np.einsum('i,irlj->lj',w,z[...,0,2:4].mean(-1))/2
    freeze=[];detail=[]
    for l in range(40):
        rank=np.argsort(-score[l],kind='stable')
        sel=rank[:4].tolist();available=rank[20:].tolist()
        ctrl=[]
        for h in sel:
            j=min(available,key=lambda j:abs(np.log((energy[l,h]+1e-30)/(energy[l,j]+1e-30))))
            ctrl.append(j);available.remove(j)
        freeze.append(dict(layer=l,H=sel,J=ctrl))
        for h in range(40):
            detail.append(dict(layer=l,head=h,H=int(h in sel),J=int(h in ctrl),cos=score[l,h],energy=energy[l,h]))
    if store:save(d/'heads.json',freeze)
    else:require(read(d/'heads.json')==freeze,'heads')
    check41(d,'dev.csv',detail,store)
if __name__=='__main__':
    calc(protocol('freeze',dict(SPEC,method='Dev only. For each block freeze 4 greatest cross-order head cosines of A minus B conditional content writes (times mean mass), equal genus and two forms. Matched non-reusing controls minimize absolute log on pooled squared A minus B write energy in lower 20 heads in descending selection order. Audit residual dose imbalance. No absolute semantic label on any single head.'),['freeze'],['survey','panel']),run)
