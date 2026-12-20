"""P4528. Exact additive scores in six blocks plus the two separable offsets."""
import p4524_base
from p4528_base import *
def field28(q,log):
    m,t,corr,get=bank27(q);n=len(corr)
    beta=coeff28();r=meta28()
    need([v['code']for v in r]==[v['code']for v in m['a']],'align')
    a,b=lex27(t,0),lex27(t,1);x,y=lex27(m,0),lex27(m,1)
    bias=np.zeros((6,2,2,n));const=np.zeros((6,2))
    C=np.zeros((6,2,n,n))
    norms=np.zeros((5,n,2,2));rms=np.zeros((5,2,2))
    for k,term in enumerate(LEX27):
        if not beta[k]:continue
        S=kernel27(x[term],y[term]);P=kernel27(x[term],b[term]).mean(1);Q=kernel27(y[term],a[term]).mean(1)
        G=kernel27(a[term],b[term]).mean()
        bias[0,:,0]+=beta[k]*(P-G);bias[0,:,1]+=beta[k]*(Q-G);const[0]+=beta[k]*G
        C[0]+=beta[k]*(S-P[:,None]-Q[None,:]+G)
    log('spelling',1,7)
    for k,(tag,l,p)in enumerate(SITES27):
        H=unit23(get(l,p));T=unit23(state27(t,l,p));mu=T.mean(0)
        H-=mu;M=H.reshape(n,2,2,-1);b0=beta[len(LEX27)+k]
        norms[k]=np.linalg.norm(M,axis=3);rms[k]=np.sqrt(((T-mu)**2).sum(3).mean(0))
        for o in (0,1):
            U=M[:,0,o];V=M[:,1,1-o];a0=mu[0,o];a1=mu[1,1-o]
            C[k+1,o]=b0*(U@V.T);const[k+1,o]=b0*(a0@a1)
            bias[k+1,o,0]=b0*(U@a1);bias[k+1,o,1]=b0*(V@a0)
        log(tag,k+2,7)
    R=C.sum(0);B=bias.sum(0);raw=R+B[:,0,:,None]+B[:,1,None,:]+const.sum(0)[:,None,None]
    err=float(abs(raw[:,:895,:895]-panel28(O27)['combined_raw']).max())
    need(err<1.e-9,'original field')
    whole=ranks28(R)
    need(np.array_equal(whole,panel28(E27)['combined_rank']),'large')
    small=ranks28(R[:,:895,:895]);need(np.array_equal(small,panel28(B27)['combined_rank']),'small')
    need(np.min(norms)>0,'norm')
    rows=[];summary=[]
    for i,v in enumerate(r):
        rows.append(dict(code=v['code'],taxon=v['taxon'],alias=v['alias'],cohort=v['source'],family=v['family'],
                         maxRank=whole[:,i].max(),rawBias=B[:,:,i].mean(),minNorm=np.min(norms[:,i])))
    for k,tag in enumerate(LABEL28):
        for d in (0,1):
            summary.append(dict(block=tag,side=['science','alternate'][d],beta=beta[k+7]if k else None,
                offsetSD=bias[k,:,d].std(),centeredSD=C[k].std(),diag=C[k].diagonal(axis1=1,axis2=2).mean(),
                normMean=norms[k-1,:,d].mean()if k else None,normCV=norms[k-1,:,d].std()/norms[k-1,:,d].mean()if k else None))
    archive20(F28,centered=C,bias=bias,constant=const,norms=norms,rms=rms,correct=corr,rank=whole)
    log('anchor',7,7)
    return dict(err=err,blocks=LABEL28,anchorSmall=int((small==1).all((0,2)).sum()),
           anchorLarge=int((whole==1).all((0,2)).sum()),limit='Grand means affect scalar levels only. The pre-existing scorer is external. All ranks match both saved panels exactly.'),rows,summary
if __name__=='__main__':
    stage28(F28,field28,SPEC28['contract'])
