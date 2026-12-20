"""Can a label-blind identity confidence forecast the model's weakest color response?"""
import p4524_base
from p4532_transfer import *
N32=R32/'forecast'
def predict32(q,log):
    r,p=samples29();m=panel28(M32);u=idx32();f=panel28(F32)
    actual=p['obs'][:164,:,:,:11].astype(float);labels=p['gold'][:164]
    hit=p['top'][:164]==labels[:,None,None]
    need(np.array_equal(winner15(p['obs'][:164],q),p['top'][:164]),'natural')
    # Diagnostic margins use grouped scores, distinct from first-token hits.
    a=np.arange(164);own=actual[a,:,:,labels]
    actual[a,:,:,labels]=-np.inf
    M=(own-actual.max(-1)).min(2)
    correct=hit.all(2)
    need(np.array_equal(correct.all(1),m['six']),'six')
    weakest=M.argmin(1);unique=(np.sort(M)[:,1]-M.min(1))>1e-7
    rows=[];out=[];pan=dict(margin=M,hit=hit);fits={}
    for pool,(ids,ix)in sides31(m).items():
        gold=weakest[ids];filt=unique[ids];n=len(ids)
        W=draw14([r[i]['family']for i in ids]);W=W/W.sum(1,keepdims=True)
        panel={}
        for name in METHODS32:
            L=f[name]
            # No true selector used. Only highest confidence anywhere in this gallery.
            P=np.stack([probabilities31(L[k][np.ix_(ids,u[k,ids].ravel())])[1].max(0).reshape(n,2).min(1)for k in range(3)],1)
            panel[name]=P.copy()
            pan[pool+'_'+name]=P
        dev=np.flatnonzero(m['train'][:164]&unique)
        constant=np.bincount(weakest[dev],minlength=3).argmax()
        panel['developmentRole']=np.tile((np.arange(3)!=constant).astype(float),(n,1))
        controls={}
        for name,P in panel.items():
            low=P.argmin(1);ties=np.diff(np.sort(P,axis=1)[:,:2],axis=1)[:,0]<=1e-12
            good=(low==gold)&~ties&filt
            missed=(~correct[ids,low])&~ties
            can=(~correct[ids]).any(1)&correct[ids].any(1)
            rows.append(dict(pool=pool,method=name,n=n,unique=int(filt.sum()),correctWorst=int(good.sum()),
                       ties=int(ties.sum()),mixed=int(can.sum()),mixedMissFound=int((missed&can).sum()),
                       **{role+'Low':int(((low==k)&~ties).sum()) for k,role in enumerate(ROLE32)}))
            controls[name]=good.astype(float)
            if name in ('align','spelling','developmentRole','native','tokensOnly'):
                for j,i in enumerate(ids):
                    out.append(dict(pool=pool,method=name,code=r[i]['code'],forecast=ROLE32[low[j]],tie=bool(ties[j]),natural=ROLE32[gold[j]],
                        unique=bool(filt[j]),right=bool(good[j]),six=bool(m['six'][i]),**{role:float(M[i,k])for k,role in enumerate(ROLE32)}))
        stats=dict(n=n,weakestCounts=[int(((gold==j)&filt).sum())for j in range(3)],
                   rightBoth=correct[ids].sum(0).tolist(),constant=ROLE32[constant])
        for name in ['spelling','developmentRole','native','tokensOnly']:
            ci21(stats,'vs'+name,W@(controls['align']-controls[name]))
        fits[pool]=stats
        log(pool,len(fits),3)
    archive20(N32,**pan)
    return dict(comparisons=fits,limit='Unsupervised weak-name rule uses maximum candidate probability per query, not the known target. Grouped score margin and color first-token success are separate. Constant role determined from development only. No ranking postselection.'),out,rows
if __name__=='__main__':
    stage32(N32,predict32,'Post hoc. Anticipate the weakest of three color margins by the smallest max identity probability, each under its own name omission, weaker prompt order. Compare to spelling and the most frequent weakest role on development. Evaluate original misses among subjects with heterogeneous success. No true candidate, reference color or future model output as input. Use at least .05 gain with family 95% lower above zero against both controls.',[M32,F32],['p4532_transfer.py'])
