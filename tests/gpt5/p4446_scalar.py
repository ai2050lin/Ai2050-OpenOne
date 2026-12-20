"""P4446. Pure screening of already-given BF16 gate and input arrays.

No model, data files, fitting calls, hooks, credential access or network.
For a single U[i,j] the ideal signed response in its one intermediate unit
is proportional to g_i*x_j. This screen does not predict logits or persistence.
Family labels define evaluation constraints only. -1 is guard-only.
Never select an address on the same rows used to claim generalization.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np

def require(ok,why):
    if not ok:
        raise ValueError(why)

def decode(bits):
    a=np.asarray(bits)
    require(a.dtype==np.uint16 and a.ndim==2 and min(a.shape)>0,'require nonempty BF16 bit matrix')
    x=(a.astype(np.uint32)<<16).view(np.float32)
    require(np.isfinite(x).all(),'nonfinite feature')
    return x.astype(np.float64)

def panel(gates,inputs,families):
    g,x=decode(gates),decode(inputs)
    y=np.asarray(families)
    require(y.ndim==1 and y.dtype.kind=='i' and len(y)==len(g)==len(x)
            and np.min(y)>=-1,'signed family IDs and aligned rows required')
    names=np.unique(y)
    require(len(names)>=2 and names[-1]>=0,'each target needs a guard')
    return g,x,y

def threshold(t):
    require(type(t) in (int,Fraction) and 0<=t<1,'use exact rational tolerance below one')
    q=Fraction(t)
    # Each product has <=16 significand bits, times <=32-bit integer is exact.
    require(q.denominator<2**32,'unsupported denominator')
    return q

@dataclass(frozen=True)
class Pick:
    family:int
    unit:int
    coordinate:int
    sign:int
    minimum:float
    spill:float

    @property
    def ratio(self):
        return Fraction(self.spill)/Fraction(self.minimum)

    @property
    def key(self):
        return (self.ratio,-self.minimum,self.unit,self.coordinate)

    @property
    def unit_dose(self):
        return Fraction(self.sign)/Fraction(self.minimum)

def scan(gates,inputs,families,tolerance=Fraction(1,10),*,tile=(64,512),tick=None):
    """Exact existence/count over every scalar, returning one training pick per family.
    Order by lowest spill/minimum, largest minimum, then lowest (unit,coordinate).
    This search permits arbitrary real rescaling and assumes fixed features. No
    16-unit weight budget here. A large dose is not a deployable intervention.
    """
    q=threshold(tolerance)
    g,x,y=panel(gates,inputs,families)
    require(len(tile)==2 and all(type(k)==int and k>0 for k in tile),'invalid tile')
    m,n=g.shape[1],x.shape[1]
    order=np.argsort(y,kind='stable')
    names,start=np.unique(y[order],return_index=True)
    groups=list(zip(names,np.split(order,start[1:]),strict=True))
    counts={int(k):0 for k in names if k>=0}
    selected={}
    why=dict(zero=0,guard=0,sign_or_missing=0,excess_spill=0,pass_count=0)
    visited=0
    if tick: tick(0,m*n)
    for i0 in range(0,m,tile[0]):
        for j0 in range(0,n,tile[1]):
            block=(min(m-i0,tile[0]),min(n-j0,tile[1]))
            peak=np.zeros(block)
            second=np.zeros(block)
            weak=np.zeros(block)
            owner=np.full(block,-1,dtype=np.int64)
            sign=np.zeros(block,dtype=np.int8)
            for family,rows in groups:
                low=np.full(block,np.inf)
                high=np.full(block,-np.inf)
                for k in rows:
                    prod=g[k,i0:i0+block[0],None]*x[k,None,j0:j0+block[1]]
                    np.minimum(low,prod,out=low)
                    np.maximum(high,prod,out=high)
                high_abs=np.maximum(high,-low)
                win=high_abs>peak
                # On an equal positive peak, keep either owner and set second=peak.
                # Multiple rows of one family must never compete with each other.
                second=np.where(win,peak,np.maximum(second,high_abs))
                np.copyto(peak,high_abs,where=win)
                np.copyto(owner,int(family),where=win)
                np.copyto(weak,np.maximum(low,-high),where=win)
                sign[win]=np.where(low[win]>0,1,-1)
            zero=peak==0
            blocked=(owner<0)&~zero
            usable=(owner>=0)&(weak>0)
            ok=usable & (second*q.denominator<=weak*q.numerator)
            why['zero']+=int(zero.sum())
            why['guard']+=int(blocked.sum())
            why['sign_or_missing']+=int(((owner>=0)&~usable).sum())
            why['excess_spill']+=int((usable&~ok).sum())
            ii,jj=np.nonzero(ok)
            why['pass_count']+=len(ii)
            if len(ii):
                who,tmp,alt=owner[ok],weak[ok],second[ok]
                # Unequal ratios of two BF16 products cannot round to the same
                # binary64: each cross product has <=32 significant bits, and
                # the ratio and cross products are in the normal double range.
                rank=np.lexsort((jj,ii,-tmp,alt/tmp,who))
                ids,first,amt=np.unique(who[rank],return_index=True,return_counts=True)
                for fam,t,c in zip(ids,first,amt,strict=True):
                    k=int(fam)
                    counts[k]+=int(c)
                    h=rank[t]
                    p=Pick(k,int(i0+ii[h]),int(j0+jj[h]),int(sign[ii[h],jj[h]]),float(tmp[h]),float(alt[h]))
                    require(p.ratio<=q,'rounded acceptance')
                    if k not in selected or p.key<selected[k].key:
                        selected[k]=p
            visited+=peak.size
            if tick:tick(visited,m*n)
    require(visited==sum(why.values())==m*n and sum(counts.values())==why['pass_count'],'bad partition')
    return counts,selected,why

def audit(gates,inputs,families,pick,tolerance=Fraction(1,10)):
    """Independent panel. Keep sign, coordinate AND unit dose from training."""
    q=threshold(tolerance)
    g,x,y=panel(gates,inputs,families)
    p=pick
    require(isinstance(p,Pick) and 0<=p.unit<g.shape[1] and 0<=p.coordinate<x.shape[1] and
            p.family>=0 and p.sign in (-1,1) and p.minimum>0 and np.isfinite(p.minimum),'bad pick')
    mask=y==p.family
    require(mask.any() and (~mask).any(),'missing target or guard')
    response=p.sign*g[:,p.unit]*x[:,p.coordinate]
    t=np.where(mask)[0]
    a=np.where(~mask)[0]
    i=int(t[np.argmin(response[t])])
    j=int(a[np.argmax(np.abs(response[a]))])
    minimum=Fraction(float(response[i]))/Fraction(p.minimum)
    spill=abs(Fraction(float(response[j])))/Fraction(p.minimum)
    return dict(passed=minimum>=1 and spill<=q,weakest=i,worst=j,minimum=minimum,spill=spill)
