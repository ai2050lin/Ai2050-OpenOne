from p4618_score import *
def run():
    check_write(L,1<<25)
    score=np.load(verified18('route1')/'scores.npy')[:,:404,:11].astype(float).reshape(4,101,4,11)
    x=center(score-score[:1]);u,v=x[1:3];target=x[3]-u-v
    coef=np.load(J/'coeff.npy')[families%4,3,1]
    assert read(J/'coeff.json')['pairs'][3]==[2,4]
    f=np.stack([u,v,u*v,u*u,v*v],-1)
    measured=center(np.einsum('nijh,nh->nij',f,coef))
    labels=['zero',*pred['methods'].tolist(),'twoSingles']
    p=np.concatenate([np.zeros_like(target[None]),pred['interaction'],measured[None]])
    err=sq(p-target).mean(-1)
    out={}
    for name,idx in strata.items():
        doc=out[name]=dict(labels=labels,loss=summary(err[:,idx].T,idx),vsZero=ci(err[0,idx]-err[5,idx],idx),vsLex=ci(err[2,idx]-err[5,idx],idx),vsEmb=ci(err[3,idx]-err[5,idx],idx),vsMean=ci(err[1,idx]-err[5,idx],idx),conditionalGain=ci(err[0,idx]-err[6,idx],idx))
        if name=='hold':print(doc)
    write(L/'i6.json',out)
    np.savez(L/'i6.npz',observed=target,estimate=p,loss=err)
if __name__=='__main__':run()