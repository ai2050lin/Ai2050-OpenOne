"""One-way exclusion certificate for targeting one part and guarding the
other part and the whole. Exact rationals, no fitted edit, no IO or model.
For ALL real v with ||v||_1 <= B and |v.other|, |v.whole| <= e,
a witness 0 < l <= 1 with B ||whole-l target-(1-l)other||_inf
< l-(2-l)e implies v.target < 1. Equality is NOT an exclusion.
"""
from fractions import Fraction as F
from dataclasses import dataclass

def _exact(x):
    # Convert numpy integer scalars to Python integers before arithmetic.
    f=F(x.item() if hasattr(x,'item') else x)
    return F(int(f.numerator),int(f.denominator))

def _vec(values):
    out=tuple(_exact(x) for x in values)
    if not out:
        raise ValueError('empty coordinate set')
    return out

@dataclass(frozen=True)
class Exclusion:
    mixing:F
    residual:F
    index:int
    limit:F

    def record(self):
        return dict(mixing=str(self.mixing),residual=str(self.residual),index=self.index,
                    upper=str(self.limit),status='excluded_for_this_site_and_scale')

def _args(target,other,whole,budget,leak):
    t,p,w=map(_vec,(target,other,whole))
    b,e=_exact(budget),_exact(leak)
    if b<=0 or e<0 or e>=1 or not len(t)==len(p)==len(w):
        raise ValueError('invalid budget, tolerance or shape')
    return t,p,w,b,e

def _at(t,p,w,b,e,l):
    err=[abs(z-l*a-(1-l)*c) for a,c,z in zip(t,p,w,strict=True)]
    k=max(range(len(t)),key=err.__getitem__)
    return Exclusion(l,err[k],k,((2-l)*e+b*err[k])/l)

def exclude(target,other,whole,budget=16,leak=F(1,10)):
    """Linear number of exact steps for the full interval, not a grid search.
    None means only that THIS certificate was inconclusive. Do not treat it
    as a feasible solution. Calling again with target and other swapped
    answers a different question. All rows must share one input scale.
    """
    t,p,w,b,e=_args(target,other,whole,budget,leak)
    lo,hi=2*e/(1+e),F(1)
    for a,c,z in zip(t,p,w,strict=True):
        for s in (-b,b):
            # (1+e + s*(a-c))*l > 2*e + s*(z-c)
            lhs,rhs=1+e+s*(a-c),2*e+s*(z-c)
            if lhs>0:
                lo=max(lo,rhs/lhs)
            elif lhs<0:
                hi=min(hi,rhs/lhs)
            elif rhs>=0:
                return None
            if lo>=hi:
                return None
    # Strict inequalities admitting 1 also admit nearby values to its left.
    witness=_at(t,p,w,b,e,(lo+hi)/2)
    if witness.limit>=1:
        raise ArithmeticError('invalid certificate')
    return witness

def verify(target,other,whole,proof,budget=16,leak=F(1,10)):
    t,p,w,b,e=_args(target,other,whole,budget,leak)
    return (isinstance(proof,Exclusion) and type(proof.mixing) is F and
            0<proof.mixing<=1 and proof.limit<1 and proof==_at(t,p,w,b,e,proof.mixing))
