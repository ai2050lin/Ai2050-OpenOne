"""Post hoc distinction between signed ranking and dual-sided suppression."""
import p4524_base
from p4530_envelope import *
K30=R30/'ordering'
GROUPS30=dict(product=[13],two=[0,1],twoProduct=[0,1,13],nine=list(range(9)),thirteen=list(range(13)),allProduct=list(range(14)))
def margin30(X,p):
    # max gap min positive - max negative subject to L1<=1
    A=X[p];B=X[~p];d=X.shape[1]
    pick=np.arange(min(len(B),64))
    for t in range(100):
        L=B[pick];g=len(A);n=len(L)
        G=np.vstack([np.c_[-A,A,np.ones(g),np.zeros(g)],np.c_[L,-L,np.zeros(n),-np.ones(n)],
                    np.r_[np.ones(2*d),0.,0.]])
        s=linprog(np.r_[np.zeros(2*d),-1.,1.],A_ub=G,b_ub=np.r_[np.zeros(g+n),1.],
            bounds=[(0,None)]*(2*d)+[(None,None)]*2,method='highs-ds',
            options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
        need(s.success,'gap '+str(s.message))
        b=s.x[:d]-s.x[d:2*d];z=B@b
        if z.max()<s.x[-1]+5.e-9:break
        pick=np.union1d(pick,np.argsort(-z,kind='stable')[:32])
    else:raise RuntimeError('steps')
    b/=max(1.,abs(b).sum())
    y=np.maximum(-s.ineqlin.marginals[:-1],0.)
    dual=np.zeros(len(p));dual[p]=y[:g]/y[:g].sum()
    dual[np.flatnonzero(~p)[pick]]=-y[g:]/y[g:].sum()
    lo=max(0.,float((A@b).min()-(B@b).max()))
    hi=float(abs(dual@X).max())
    need(abs(hi-lo)<5e-8,'margin duality')
    return lo,hi,b,dual
def order30(q,log):
    r,m,owner,F=scores30(q,log);env=panel28(J30)
    cases=[];rows=[];pan={};six=m['six'][:164]
    for k,ids in GROUPS30.items():
        W=[];U=[];bounds=[];alpha=[];dual=[]
        for i in range(164):
            X=np.stack([a[i]for a in F]+[F[0][i]*F[1][i]],1)[:,ids]
            p=owner==i;lo,hi,b,u=margin30(X,p);W.append(b);U.append(u)
            if len(ids)in (1,3):
                v,w,d=solve30(np.c_[np.ones(len(X)),X],p)
                alpha.append(w);dual.append(d);a,c=v['low'],v['high']
            else:a,c=env['range'+str(len(ids))][i]
            need(a<=.5000001 or lo>1.e-7,'necessary order')
            cases.append(dict(code=r[i]['code'],group=k,six=bool(six[i]),gap=lo,gapUpper=hi,on=a,onUpper=c))
            bounds.append([lo,hi,a,c])
            if (i+1)%82==0:log(k,i+1,164)
        if alpha:pan[k+'_beta']=np.array(alpha);pan[k+'_dual']=np.array(dual)
        pan[k+'_bounds']=np.array(bounds);pan[k+'_U']=np.array(U);pan[k+'_W']=np.array(W)
        a,b,c,d=np.array(bounds).T
        rows.append(dict(group=k,separable=int((a>1.e-7).sum()),ambig=int(((a<=1.e-7)&(b>1.e-7)).sum()),
            orderedSix=int(((a>1.e-7)&six).sum()),protected=int((c>.5000001).sum()),
            protectedSix=int(((c>.5000001)&six).sum()),ambigOn=int(((c<=.5000001)&(d>=.4999999)).sum()),
            maxWidth=float(abs(a-b).max())))
    archive20(K30,**pan)
    return dict(limit='Exposed, oracle per target, signed L1 unit budget on scores. Not a method. Numerical 1e-7 ranking tolerance. A gap is necessary for affine suppression, not sufficient. A general nonlinear separator is outside the test.'),cases,rows
if __name__=='__main__':
    stage30(K30,order30,'Post hoc. Distinguish order failure vs two-sided calibration. Same 8208 records per target. Upper-bound signed linear rankings with L1<=1 by infinity norm of positive minus negative convex mixtures. Require gap>1e-7. Include original product and two plus product controls for affine .5/.1 envelopes. No threshold selection or deployment.',[M30,F30,X30,T30,J30],['p4530_envelope.py','p4530_trajectory.py'])
