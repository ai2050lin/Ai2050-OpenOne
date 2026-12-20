"""Symmetric matching of previously unseen labels in family disjoint flower galleries."""
import p4524_base
from p4532_base import *
SPELL32=['chars','tokens','letters','length','firstWord','lastWord']
POOLED32=SPELL32+['span12','span20']
METHODS32={
 'spelling':SPELL32,'mean':['span12','span20'],'last':['name12','both20','last34'],
 'pool':POOLED32,'embed':SPELL32+['late0','span0'],
 'align':POOLED32+['late12','late20'],
 'masked':POOLED32+['masked12','masked20'],
 'early':POOLED32+['late0','masked0'],
 'tokensOnly':['late12','late20'],'native':['span12','span20','twoHeads','z33'],
 'joint':POOLED32+['late12','late20','both20','last34','twoHeads','z33']}
def expand32(x,k):
    a,b=x[np.arange(3)!=k]
    return np.maximum(a,b),np.minimum(a,b)
def fit32(q,log):
    m=panel28(M32);dev,cols=sides31(m)['development'];owner=m['owner'];S=panel28(S32);T=panel28(T32)
    keys=list(dict.fromkeys(sum(METHODS32.values(),[])))
    B={k:(S[k]if k in S else T[k]).max(2)for k in keys}
    Q=[fold32(m,dev,cols,k)for k in range(3)]
    train=[(dev[:,None]==owner[j]).ravel()for j in Q]
    y=np.concatenate(train).astype(float)
    need(y.sum()==616 and len(y)==89*(3246+3328+3246),'development')
    need(all(np.isin(m['ids'][j],np.flatnonzero(m['train'])).all()for j in Q),'isolation')
    def ex(k,t,j):
        a,b=B[k][np.arange(3)!=t][:,dev][:,:,j]
        return np.stack([np.maximum(a,b),np.minimum(a,b)],-1).reshape(-1,2)
    D={k:np.vstack([ex(k,t,j)for t,j in enumerate(Q)])for k in keys}
    rows=[];cases=[];pan={};log('basis',1,len(METHODS32)+1)
    for n,(name,ks)in enumerate(METHODS32.items()):
        A=np.hstack([D[k]for k in ks]).astype(float)
        coeff,loss,grad=fit31(A,y)
        fields=[]
        for t in range(3):
            L=np.full((164,8208),coeff[0])
            for i,k in enumerate(ks):
                h,l=expand32(B[k],t)
                L+=coeff[i*2+1]*h.astype(float)+coeff[i*2+2]*l.astype(float)
            fields.append(L)
        F=np.stack(fields)
        drift=float(abs(np.concatenate([F[k][np.ix_(dev,j)].ravel()for k,j in enumerate(Q)])-(A@coeff[1:]+coeff[0])).max())
        need(drift<1.e-8,'scores')
        rows.append(dict(method=name,rows=len(y),positive=int(y.sum()),cols=A.shape[1],loss=loss,gradient=grad,replay=drift))
        for k,v in zip(['intercept']+[s+suffix for s in ks for suffix in ('_max','_min')],coeff):
            cases.append(dict(method=name,feature=k,weight=v))
        pan[name]=F;pan[name+'_coef']=coeff
        del A,F,fields
        log(name,n+2,len(METHODS32)+1)
    archive20(F32,**pan)
    return dict(methods=METHODS32,limit='Other historical synonyms covered only in the historical fold. Background repeated across folds, same subjects. Only non-support columns evaluated. Never use held labels to refit.'),cases,rows
if __name__=='__main__':
    stage32(F32,fit32,dict(design=SPEC32['transfer'],inputs=METHODS32,rule='Per representation, max across support orders, then max and min over allowed anchors (symmetric, no slot or role coefficients). All available non-enrollment queries per fold. Minimize summed logistic loss + half squared standardized coefficients, unpenalized intercept. No calibration after fitting. Evaluate on other families including all their background. No retuning of P4531 parameters.'),[M32,T32,S32])
