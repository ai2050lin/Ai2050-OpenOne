"""Candidate for the NEXT registered analysis. No observations, files or model.
Compare one clipped linear score with a fixed partition of two clipped scores.
Scores share ONE total L1 cap. No intercept or row-specific prediction rule.
A failure excludes the assigned protection contract, not all two-unit functions.
"""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, hstack, vstack, csr_matrix
from p4441_write_bounds import _lift, Interval

CAP=F(16)
EPS=F(1,10)


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def arrays(target,guards):
    require(isinstance(guards,(list,tuple)) and len(guards) in (1,2),'one or two branches')
    t=np.asarray(target,dtype=np.float64)
    ps=[np.asarray(x,dtype=np.float64) for x in guards]
    require(all(a.ndim==2 and a.size and a.shape[1]==t.shape[1] and np.isfinite(a).all()
                for a in (t,*ps)),'matrices')
    return t,ps


def predict(x,weights,scale):
    """Display only. The exact certificate, not a floating preview, determines status."""
    x,w=np.asarray(x,dtype=float),np.asarray(weights,dtype=float)
    require(w.ndim==2 and len(w) in (1,2) and x.ndim==2 and x.shape[1]==w.shape[1]
            and scale>=0 and np.isfinite(x).all() and np.isfinite(w).all(),'features')
    return np.maximum(0,(x@w.T).min(axis=1)*float(scale))


def verify(target,guards,v,alpha,beta):
    t,ps=arrays(target,guards)
    k,d=len(ps),t.shape[1]
    v,alpha,beta=[np.asarray(a,dtype=float) for a in (v,alpha,beta)]
    require(v.shape==(k,d) and alpha.shape==(k,len(t)) and beta.shape==(sum(map(len,ps)),)
            and (alpha>=0).all() and (beta>=0).all() and np.any(alpha>0)
            and all(np.isfinite(a).all() for a in (v,alpha,beta)),'invalid or signed dual')
    vi,vd=_lift(v)
    ti,td=_lift(t)
    # A common dyadic divisor cancels when dividing the dual by sum(alpha).
    coeff,_=_lift(np.concatenate([alpha.ravel(),beta]))
    ai=coeff[:alpha.size].reshape(alpha.shape)
    bi=coeff[alpha.size:]
    norm=F(sum(abs(j) for j in vi.flat),vd)
    weakest=F((ti@vi.T).min(),td*vd)
    peak=F(0)
    residual=F(0)
    off=0
    for j,p in enumerate(ps):
        pi,pd=_lift(p)
        q=bi[off:off+len(p)]
        off+=len(p)
        # Only positive protected responses count after the lower clip.
        peak=max(peak,F(max(pi@vi[j]),pd*vd))
        diff=(ti.T@ai[j])*pd-(pi.T@q)*td
        residual=max(residual,F(max(abs(diff)),td*pd))
    scale=1/max(F(1),norm/CAP,peak/EPS) if weakest>0 else F(0)
    upper=(CAP*residual+EPS*sum(bi))/sum(ai.flat)
    cert=Interval(weakest*scale,upper,scale,peak*scale,norm*scale)
    require(0<=cert.lower<=cert.upper and cert.norm<=CAP and cert.guarded<=EPS,'invalid interval')
    return cert


def solve(target,guards):
    """One guard block for a clipped baseline. Two blocks for the agreed AND contract."""
    t,ps=arrays(target,guards)
    k,d=len(ps),t.shape[1]
    cases=block_diag([csr_matrix(t)]*k,format='csr')
    protected=block_diag([csr_matrix(p) for p in ps],format='csr')
    pos,neg=cases.shape[0],protected.shape[0]
    matrix=vstack([
        hstack([-cases,cases,csr_matrix(np.ones((pos,1)))]),
        hstack([protected,-protected,csr_matrix((neg,1))]),
        csr_matrix(np.r_[np.ones(2*k*d),0][None,:])],format='csr')
    result=linprog(np.r_[np.zeros(2*k*d),-1],A_ub=matrix,
        b_ub=np.r_[np.zeros(pos),np.full(neg,float(EPS)),float(CAP)],
        bounds=[(0,None)]*(2*k*d)+[(None,None)],method='highs',
        options=dict(time_limit=45,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not result.success:
        raise ArithmeticError('no certificate: '+result.message)
    dual=np.maximum(-result.ineqlin.marginals,0)
    proof=dict(v=(result.x[:k*d]-result.x[k*d:2*k*d]).reshape(k,d),
               alpha=dual[:pos].reshape(k,len(t)),beta=dual[pos:pos+neg])
    return verify(t,ps,**proof),proof


def candidate(x,code):
    """Same pooled divisor as P4447. 'code' creates constraints only."""
    x=np.asarray(x,dtype=float)
    code=np.asarray(code)
    require(x.ndim==2 and code.shape==(len(x),) and
            [int(np.sum(code==v)) for v in (0,1,2,4,8)]==[4,4,4,228,8] and len(x)==248,
            'requires exact validated P4447 group layout')
    t=x[code==0]
    same=x[(code==1)|(code==2)]
    rest=x[(code==4)|(code==8)]
    return dict(single_clip=solve(t,[x[code!=0]]),split_clip=solve(t,[same,rest]))
