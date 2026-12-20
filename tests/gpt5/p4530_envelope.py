"""Oracle envelopes, evaluated on exposed data. NOT a deployable selector."""
import p4524_base
from p4530_trajectory import *
from scipy.optimize import linprog
J30=R30/'envelope'
def scores30(q,log):
    r,m=samples29();O=panel28(O29);S=panel28(S29);Y=panel28(F30)['y'];E=panel28(X30)
    _,t,_,get=bank27(q);w=m['who'][:164]
    owner=np.r_[O['owner'],np.repeat(np.arange(164),4),np.full(620,-1)]
    fit={};past={}
    for l in (12,20,*range(27,35)):
        a=int(l!=12)*3;H=get(l,a)
        P=np.concatenate([H[w],state27(t,l,a)]).reshape(-1,5120)
        if l in (20,27):past[l]=P
        if l!=20:fit['h'+str(l)]=S['name12_W'if l==12 else 'answer34_W']@unit23(P).T
        if l in (27,33):fit['end'+str(l)]=E['end'+str(l)+'_W']@unit23(P).T
        if l in (27,34):
            k='earlyDelta'if l==27 else 'lateDelta'
            fit[k]=E[k+'_W']@unit23(P-past[l-7]).T
        log('fit'+str(l),len(fit),14)
    keys=['h12']+NAMES30
    old=[O['response'][:,:,0]]+list(Y[::-1])+[E[k]for k in NAMES30[8:]]
    for k in keys[:2]+keys[-4:]:
        need(abs(fit[k]-(owner[6932:]==np.arange(164)[:,None])).max()<1e-9,'fit')
    return r,m,owner,[np.hstack([o,fit[k]])for k,o in zip(keys,old)]
def solve30(D,positive):
    # Max min positive, with every negative entry bounded in magnitude by .10.
    P=D[positive];A=D[~positive];dim=D.shape[1]
    # Start with a deterministic spanning subset, add the worst missed constraints.
    sigma=float(np.linalg.svd(A,compute_uv=False)[-1])
    need(sigma>1.e-8,'rank')
    _,_,idx=scipy.linalg.qr(A.T,pivoting=True,mode='economic')
    pick=idx[:max(32,dim)]
    for iteration in range(100):
        L=A[pick];n=len(L)
        G=np.vstack([np.c_[-P,np.ones(len(P))],np.c_[L,np.zeros(n)],np.c_[-L,np.zeros(n)]])
        rhs=np.r_[np.zeros(len(P)),np.full(n*2,.1)]
        s=linprog(np.r_[np.zeros(dim),-1.],A_ub=G,b_ub=rhs,bounds=(None,None),method='highs-ds',
               options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
        need(s.success,'LP '+str(s.message))
        b=s.x[:-1];z=abs(A@b)
        if z.max()<=.10000002:break
        pick=np.union1d(pick,np.argsort(-z,kind='stable')[:24])
    else:raise RuntimeError('iterations')
    b*=.10/max(.1,float(z.max()))
    # Convex positive mixture equals signed negative combination + residual.
    # Use ||b||2 <= .1*sqrt(nNeg)/sigma_min for any feasible coefficients.
    a=np.maximum(0.,-s.ineqlin.marginals);m=len(P);norm=a[:m].sum()
    w=a[:m]/norm;v=(a[m:m+n]-a[m+n:])/norm
    R=w@P-v@L;err=float(np.linalg.norm(R))
    lo=float((P@b).min());hi=.1*(float(abs(v).sum())+err*np.sqrt(len(A))/sigma)
    need(abs(hi-lo)<2e-6 and err<1.e-7 and abs(A@b).max()<=.100000001,'duality')
    dual=np.zeros(len(D));dual[positive]=w;dual[np.flatnonzero(~positive)[pick]]=-v
    return dict(low=lo,high=float(hi),sigma=sigma,residual=err,iterations=iteration+1,passable=bool(lo>.5000001),
        uncertain=bool(lo<=.5000001 and hi>=.4999999)),b,dual
def env30(q,log):
    r,m,owner,F=scores30(q,log);cases=[];rows=[];pan=dict(owner=owner)
    for k in [2,9,13,14]:
        B=[];Q=[];info=[];old=pan.get('bounds')
        for i in range(164):
            V=[np.ones(len(owner))]+[a[i]for a in F[:k]]
            if k==14:V.append(F[0][i]*F[1][i])
            D=np.stack(V,1)
            z,b,c=solve30(D,owner==i)
            B.append(b);Q.append(c);info.append([z['low'],z['high']])
            cases.append(dict(code=r[i]['code'],dims=k,six=bool(m['six'][i]),**z))
            if (i+1)%41==0:log(str(k),i+1,164)
        a=np.array(info)
        if old is not None:need((a[:,1]+2.e-6>=old[:,0]).all(),'nest')
        pan['bounds']=a;pan['range'+str(k)]=a;pan['beta'+str(k)]=np.array(B);pan['dual'+str(k)]=np.array(Q)
        ok=a[:,0]>.5000001
        rows.append(dict(dims=k,n=164,witness=int(ok.sum()),no=int((a[:,1]<.4999999).sum()),six=int((ok&m['six'][:164]).sum()),
           median=float(np.median(a[:,0])),maxWidth=float(abs(a[:,1]-a[:,0]).max()),
           codes=' '.join(r[i]['code']for i in np.flatnonzero(ok))))
    del pan['bounds']
    archive20(J30,**pan)
    return dict(limit='Post hoc capacity of a separate affine function per selector with full access to evaluation data. Not fitted on development only, not deployable. Absolute .1 protection and .5 minimum, all training constraints using measured scores, signed coefficients, bias allowed. Floating point primal and dual checks, no causal interpretation.'),cases,rows
if __name__=='__main__':
    stage30(J30,env30,'Exposed oracle upper bound only. Can even arbitrary signed affine recombination meet the original .50/.10 constraints? 2,9,13 nested coordinates and 14th original product. Include four fitted positives per identity, 155x4 background and all actual evaluation names. Save dual witnesses and coefficients. Maximize weakest true activation under two-sided .10 protection. Need primal/dual gap below 2e-6. No tuning, no new validation.',[M30,F30,X30,T30],['p4530_trajectory.py'])
