"""Permutation of common queries jointly within each genus. Exposed diagnostic only."""
import p4524_base
from p4532_siblings import *
U32=R32/'permutation'
def perm32(q,log):
    m=panel28(M32);u=idx32();r,_=samples29();s=panel28(F32);B=panel28(B32)
    i,j=B['pair'].T;ev=~m['train'][i];i=i[ev];j=j[ev];col=np.arange(len(i))
    groups={}
    for z in np.unique(np.r_[i,j]):
        groups.setdefault((r[z]['family'],r[z]['genus']),[]).append(z)
    rng=np.random.default_rng(4532);n=8192
    order=np.tile(np.arange(164,dtype=np.int32),(n+1,1))
    for members in groups.values():
        x=np.array(members)
        order[1:,x]=x[np.argsort(rng.random((n,len(x))),axis=1)]
    a=order[:,i];b=order[:,j]
    off=m['offsets'];tok=m['tokens']
    def tokens(z):return set(tok[off[z]:off[z+1]])
    C=[tokens(z)for z in u[2,:,0]]
    A=[tokens(x)|tokens(y)for x,y in zip(u[0,:,0],u[1,:,0])]
    possible=np.array([[not ((A[g]|A[h])&v)for v in C]for g,h in zip(i,j)])
    clean=possible[col,a]&possible[col,b]
    need(len(i)==103 and len(groups)==21 and np.array_equal(clean[0],B['clean'][2,ev])and clean.any(1).all(),'common')
    pan=dict(order=order,clean=clean,ii=i,jj=j);cases=[];rows=[]
    for k,method in enumerate(METHODS32):
        f=s[method][2]
        margin=f[i][:,u[2]]-f[j][:,u[2]]
        hit=(margin.min(-1)[col,a]>1e-7)&(margin.max(-1)[col,b]<-1e-7)
        need(np.array_equal(hit[0],(B[method][2,ev]>1e-7).all((1,2))),'same result')
        pan[method]=hit
        for subset,cond in [('all',np.ones_like(clean)),('clean',clean)]:
            ids=cond[0];total=cond.sum(1)
            v=(hit&cond).sum(1)/total
            null=v[1:];p=float((1+np.sum(null>=v[0]))/(n+1))
            W=draw14([r[z]['family']for z in i[ids]])
            T=hit[0,ids].astype(float)-pan['spelling'][0,ids].astype(float)
            row=dict(method=method,subset=subset,n=int(total[0]),paired=int(hit[0,ids].sum()),
                 score=float(v[0]),null=float(null.mean()),nullLo=float(np.quantile(null,.025)),nullHi=float(np.quantile(null,.975)),
                 p=p,bonf22=min(1.,22*p),families=len(set(r[z]['family']for z in i[ids])))
            ci21(row,'gain',W@T/W.sum(1))
            rows.append(row)
        log(method,k+1,len(METHODS32))
    for t,(g,h)in enumerate(zip(i,j)):
        cases.append(dict(code=r[g]['code'],other=r[h]['code'],genus=r[g]['genus'],clean=bool(clean[0,t]),
            **{name:bool(pan[name][0,t])for name in METHODS32}))
    archive20(U32,**pan)
    return dict(n=n,seed=4532,paired=len(i),genera=len(groups),cleanRange=[int(clean[1:].sum(1).min()),int(clean[1:].sum(1).max())],
        limit='Exposed, exploratory. A shared within-genus permutation moves both orders and recomputes lexical eligibility. Null assumes exchangeability of common names within genus. Conditional on fixed models, exposures and gallery. p for association, NOT for neural vs spelling. Gain vs spelling resamples families of actual pairs. Does not identify a causal mechanism.'),cases,rows
if __name__=='__main__':
    stage32(U32,perm32,'Post hoc. Fixed all 103 evaluation pairs and dynamic no-shared-token mask, including matched pairs in both orders. Compare the rate in 8192 genus-block reassignments, one-sided permutation p with plus one, 22-test Bonferroni. Separate paired percentile interval for improvement over spelling by resampling families 4000 times.',[M32,F32,B32],['p4532_transfer.py','p4532_siblings.py'])
