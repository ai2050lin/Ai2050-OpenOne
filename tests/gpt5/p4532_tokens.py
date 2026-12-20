"""Late interaction over variable token counts. Exact catalog including all rivals."""
import p4524_base
from p4532_base import *
def maxpool32(C,b,e):
    # Each row is a support token, each column is a query token.
    p=np.maximum.reduceat(C,b[:-1],axis=0)
    r=np.maximum.reduceat(C,e[:-1],axis=1)
    p[p<-1.5]=0.;r[r<-1.5]=0.
    return .5*(np.add.reduceat(p,e[:-1],axis=1)/np.diff(e)+np.add.reduceat(r,b[:-1],axis=0)/np.diff(b)[:,None])
def ranges32(u,cuts):
    return np.concatenate([np.arange(cuts[j],cuts[j+1])for j in u])
def token32(q,log):
    m=panel28(M32);tok=m['tokens'];c=m['offsets'];u=m['indices'].ravel()
    idx=ranges32(u,c);v=np.cumsum(np.r_[0,np.diff(c)[u]])
    ref=ranges32(eligible31(m),c)
    n=len(c)-1;block=128;steps=(n+block-1)//block
    cases=[];rows=[];pan={}
    for h,l in enumerate((0,12,20)):
        X=B17(arr31(f'span{l}'))
        X/=np.linalg.norm(X,axis=1,keepdims=True)
        mu=X[ref].mean(0,dtype=float)
        X-=mu.astype(np.float32);X/=np.linalg.norm(X,axis=1,keepdims=True)
        T=X[idx];Y=np.empty((len(u),n),np.float32);N=np.empty_like(Y)
        for j in range(0,n,block):
            e=c[j:j+block+1];d=e-e[0]
            C=T@X[e[0]:e[-1]].T
            Y[:,j:j+block]=maxpool32(C,v,d)
            C[tok[idx,None]==tok[e[0]:e[-1]]]=-2.
            N[:,j:j+block]=maxpool32(C,v,d)
            if not (j//block)%8 or j+block>=n:log('hs'+str(l),steps*h+j//block+1,3*steps)
        for name,M in [('late',Y),('masked',N)]:
            diff=float(abs(M[:,u]-M[:,u].T).max())
            need(diff<3e-6 and np.isfinite(M).all()and abs(M).max()<1.000003,'matrix')
            if name=='late':need(abs(M[np.arange(len(u)),u]-1).max()<3e-6,'self')
            key=name+str(l);pan[key]=M.reshape(3,164,2,n)
            rows.append(dict(method=key,symmetry=diff,anchorRows=len(u),queryRows=n,min=float(M.min()),max=float(M.max())))
            for i in range(164):
                for k in range(3):
                    a=pan[key][np.arange(3)!=k,i].reshape(4,n)
                    x=a[:,idx32()[k,i]]
                    cases.append(dict(method=key,target=i,role=ROLE32[k],best=float(x.max()),weak=float(x.max(0).min())))
        pan['mu'+str(l)]=mu;del X,T,C
    archive20(T32,**pan)
    return dict(referenceTokens=len(ref),spanTokens=len(tok),width=5120,limit='FP32 dot products for full support by all queries. Symmetric maximum average, no one-to-one match constraint. Identical token masking retains spelling correlations and causal prefix content.'),cases,rows
if __name__=='__main__':stage32(T32,token32,SPEC32['align']+' <3e-6 symmetry and self-similarity checks. Store full matrices for opposing order diagnostics.',[M32])
