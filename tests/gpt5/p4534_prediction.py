"""Freeze whole profiles before pair colors are applied. Separate source & target."""
import p4524_base
from p4534_features import *
def scores34(indices):
    origin=sites31()['origin'][indices.ravel()]
    out=np.zeros((len(origin),16),float)
    for d,root in enumerate(DIR30):
        ix=np.where(origin[:,0]==d)[0]
        if len(ix):
            files15(root,['scores.npy'])
            out[ix]=np.load(root/'scores.npy',mmap_mode='r')[origin[ix,1]]
    need(np.isin(origin[:,0],np.arange(6)).all() and np.isfinite(out[:,:11]).all(),'scores')
    return out.reshape(*indices.shape,16)
def center34(v):
    Z=v[...,:11].astype(float)
    return Z-Z.mean(-1,keepdims=True)
def solve34(K,train,Y,groups=None):
    # Penalize all features except the intercept. K rows = all, columns = train.
    n=len(train);p=Y.shape;T=Y.reshape(n,-1)
    A=np.eye(n+1);A[:n,:n]+=K[train];A[-1,:]=1.;A[:,-1]=1.;A[-1,-1]=0.
    inv0=np.linalg.inv(A)
    beta=inv0[:,:n]@T
    fit=(K@beta[:-1]+beta[-1]).reshape(len(K),*p[1:])
    if groups is None:return fit
    # Exact leave-whole-family-out prediction residuals on development data.
    R=np.empty_like(T)
    for g in np.unique(groups):
        ii=np.flatnonzero(groups==g)
        R[ii]=np.linalg.solve(inv0[np.ix_(ii,ii)],beta[ii])
    return fit,R.reshape(p)
def predict34(q,log):
    m=panel28(M34);u=m['U'];tr=np.flatnonzero(m['eligible']);family=m['family'][tr]
    K=panel28(K34);yn=center34(scores34(u[tr]));n=len(u)
    loo=[];fits=[];rows=[];cases=[];pan={}
    for t in range(2):
        y,err=solve34(K['letters'][t],tr,yn[:,t],family)
        fits.append(y);loo.append(err)
        h=family==family[0]
        B=solve34(K['letters'][t][:,~h],tr[~h],yn[~h,t])
        delta=abs(B[tr[h]]-yn[h,t]+err[h]).max()
        need(delta<1.e-8,'loo')
        rows.append(dict(held=t,subjects=n,dev=len(tr),families=len(set(family)),loo=float(delta)))
    pan['lexFit']=np.stack(fits,1);pan['loo']=np.stack(loo,1)
    # KRR across names. Only source profile and source residual available at test.
    pooled=np.zeros_like(K['letters'])
    for k in KEY34:pooled+=K[k]/len(KEY34)
    methods=KEY34+['pooled','carry','output','constant']
    for h,name in enumerate(methods):
        pred=[]
        for t in range(2):
            s=1-t;T=np.stack([yn[:,t],loo[t]],1)
            if name=='carry' or name=='output':
                source=center34(scores34(u[:,s]))
                if name=='carry':P=np.stack([source,source-fits[s]],1)
                else:
                    z=source.reshape(n,-1);mu=z[tr].mean(0)
                    z=z-mu;scale=(z[tr]**2).sum(1).mean()
                    P=solve34(z@z[tr].T/scale,tr,T)
            elif name=='constant':
                P=np.broadcast_to(T.mean(0),(n,2,2,11)).copy()
            else:
                G=pooled[s] if name=='pooled'else K[name][s]
                P=solve34(G,tr,T)
            need(P.shape==(n,2,2,11)and np.isfinite(P).all(),'prediction')
            pred.append(P)
            cases.append(dict(method=name,held=t,raw=float(P[:,0].std()),residual=float(P[:,1].std())))
        pan[name]=np.stack(pred,1)
        log(name,h+1,len(methods))
    archive20(F34,**pan)
    return dict(methods=methods,keys=KEY34,limit='Predictions by held name view: raw then lexical residual. No reference colors, target-view latent states or target output as predictor. lexFit of held name used later to grade residual truth only. Output controls see true two-order source scores. Development fitted rows not evaluated for claims.'),cases,rows
if __name__=='__main__':stage34(F34,predict34,SPEC34['method'],[M34,K34],['p4534_features.py'])
