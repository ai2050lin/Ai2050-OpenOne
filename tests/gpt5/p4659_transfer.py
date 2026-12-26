"""Exploratory after forecast seal. Algebraic sources of transfer errors and stricter controls."""
from p4659_metrics import *
def transfer(tag):
    items=read(B/'pairs.json')
    y=measured(tag,3)
    eligible=np.array([a['both']for a in items])
    groups=np.array([a['group']for a in items])
    matrix=(groups[:,None]==groups[None,:])&(np.arange(len(items))[:,None]//2!=np.arange(len(items))[None,:]//2)&eligible[None,:]
    has=eligible&matrix.any(1)
    summary=[]
    for j in [0,1]:
        metrics={}
        m2={}
        for mode in ['swap','off']:
            for branch,key in [(1,'D'),(2,'V')]:
                r=local(y,'open')[branch][j]
                q=local(y,mode)[branch][j]
                err=energy(r-q)
                rn,qn=np.sqrt(energy(r)),np.sqrt(energy(q))
                size=(rn-qn)**2
                turn=2*rn*qn*(1-cosine(r,q))
                assert np.allclose(err,size+turn,rtol=1e-7,atol=1e-13)
                wt=matrix/np.maximum(matrix.sum(1,keepdims=True),1)
                alt=(wt*energy(q[:,None]-r[None])).sum(1)
                pre=mode+'_'+key
                metrics[pre+'_angleShare']=(turn,err)
                metrics[pre+'_sizeShare']=(size,err)
                metrics[pre+'_turn']=(turn,energy(q))
                metrics[pre+'_size']=(size,energy(q))
                m2[pre+'_classGain']=((alt-err)[has],energy(q)[has])
        strict=[a for a,h in zip(items,has)if h]
        summary.append(dict(decomposition=report(items,metrics),
            within=report(strict,m2)['strict']if strict else {},
            nGroups=len(set(groups[has])),nPairs=int(has.sum()//2)))
    write(B/(tag+'_transfer.json'),summary)
    print(tag,summary[0]['nGroups'],summary[0]['nPairs'])
if __name__=='__main__':
    check_write(B,64<<20)
    for t in sys.argv[1:]or tags:transfer(t)
