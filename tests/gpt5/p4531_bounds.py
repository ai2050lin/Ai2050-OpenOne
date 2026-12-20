"""Diagnostic limits from old scores, never a deployment calibration."""
import p4524_base
from p4531_competition import *
B31=R31/'bounds'
def band31(y,x):
    # Positive queries demand alpha >= y[0] + lambda*y[1].
    # Negative queries demand alpha <= x[0] + lambda*x[1].
    h=x[0][None,:]-y[0][:,None];d=y[1][:,None]-x[1][None,:]
    flat=(d==0)&(h<0)
    ratio=np.divide(h,d,out=np.zeros_like(h),where=d!=0)
    lo=max(0.,float(ratio[d<0].max(initial=0.)))
    hi=float(ratio[d>0].min(initial=np.inf))
    good=not flat.any() and lo<=hi
    if good:
        w=(lo+hi)*.5 if np.isfinite(hi) else lo+1.
        a=float((y[0]+w*y[1]).max());b=float((x[0]+w*x[1]).min())
        need(a<=b*(1+1e-8),'interval')
        return True,w,(a+b)*.5
    return False,-1.,-1.
def bounds31(q,log):
    src=panel28(G31);m=sites31();r=readcsv16(M31)
    tab=readcsv16(G31);cases=[];rows=[]
    for method in ['condition','noProduct','one','spelling','hybrid']:
        for pool,(ids,ix) in sides31(m).items():
            v=src[method][np.ix_(ids,ix)];a=np.exp(v)
            need(abs(v).max()<300,'range')
            # Exclude target from rival mass without subtractive cancellation.
            before=np.cumsum(a,axis=0);after=np.cumsum(a[::-1],axis=0)[::-1]
            b=np.zeros_like(a);b[1:]=before[:-1];b[:-1]+=after[1:]
            ok=[z['passed']=='True'for z in tab if z['pool']==pool and z['method']==method and z['op']=='compete']
            own=m['owner'][ix];g=m['group'][ids];six=m['six'][ids]
            allFlags=[]
            for j,i in enumerate(ids):
                p=own==i;n=~p;s=a[j];c=b[j]
                lo=max(0.,float(((9*s[n]-1)/c[n]).max()))
                hi=float(((s[p]-1)/c[p]).min())
                orig=bool(lo<=1.<=hi);alone=bool(lo==0. and hi>=0.)
                need(orig==ok[j],'calibration')
                static=bool(9*s[n].max()<=s[p].min())
                dual,w,t=band31((1/s[p],c[p]/s[p]),(1/(9*s[n]),c[n]/(9*s[n])))
                if dual:
                    val=t*s/(1+t*s+w*c)
                    need(val[p].min()>=.5-1e-9 and val[n].max()<=.1+1e-9,'oracle witness')
                # Dominance under every monotone rule, not just this parametric one.
                positive=np.flatnonzero(p);negative=np.flatnonzero(n)
                exceed=np.minimum(v[j,n,None]-v[j,p],np.log(c[p])-np.log(c[n,None]))
                u,k=np.unravel_index(exceed.argmax(),exceed.shape)
                margin=float(exceed[u,k]);bad=margin>1e-7
                need(not (bad and dual) and (dual or not (lo<=hi or static)),'nest')
                row=dict(pool=pool,method=method,code=r[i]['code'],group=int(g[j]),six=bool(six[j]),alone=alone,fixed=orig,
                    weak=hi<0,conflict=bool(0<=hi<lo),lambdaPossible=lo<=hi,alphaPossible=static,bothPossible=bool(dual),dominated=bool(bad),
                    lower=lo,upper=hi,witnessLambda=w,witnessAlpha=t,p=int(ix[positive[k]]),q=int(ix[negative[u]]),
                    rival=r[m['ids'][ix[negative[u]]]]['code'],margin=margin,logitP=float(v[j,positive[k]]),logitQ=float(v[j,negative[u]]),
                    logCompetitorsP=float(np.log(c[positive[k]])),logCompetitorsQ=float(np.log(c[negative[u]])))
                cases.append(row);allFlags.append(row)
            for kind,mask in [('all',np.ones(len(ids),bool)),('40',g==0),('110',g==1),('14',g==2),('six',six)]:
                a0=[z for z,k in zip(allFlags,mask) if k]
                rows.append(dict(pool=pool,method=method,group=kind,n=len(a0),**{k:sum(bool(v[k]) for v in a0) for k in
                    ['alone','fixed','weak','conflict','lambdaPossible','alphaPossible','bothPossible','dominated']}))
        log(method,len(rows),75)
    return dict(limit='Upper limits on exposed fitted external scores. Independent one-target gain and rival multiplier nonnegative. No changes adopted, no threshold sweep. Alpha-only uses lambda=0. Dominance suffices to rule out any increasing-own/decreasing-competition scalar response.'),cases,rows
if __name__=='__main__':
    stage31(B31,bounds31,'Post hoc necessary conditions, no adoption of fitted parameters. For s=exp(target score), c=sum exp(all other known selectors), check alpha*s/(1+alpha*s+lambda*c) at fixed alpha=1, arbitrary lambda>=0. Also envelope for independent alpha>0 and lambda>=0 by pairwise inequalities. Test non-target both stronger and less opposed by 1e-7 in logs. Same .5/.1, all queries.',[M31,G31],['p4531_competition.py','p4531_static.py'])
