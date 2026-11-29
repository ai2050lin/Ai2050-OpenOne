"""Check an ordered nonnegative FP32 scale interval with exact dyadic arithmetic."""
from collections import deque
from fractions import Fraction
import math

import numpy as np

from colon_attain_solver import move, rank, scalar


HI=rank(16)
ANGLE=Fraction(95,100)**2


def dyadic_dot(x,y):
    terms={}
    for a,b in zip(x,y,strict=True):
        if a and b:
            n, d = float(a).as_integer_ratio()
            w, e = float(b).as_integer_ratio()
            shift=(d*e).bit_length()-1
            terms[shift]=terms.get(shift,0)+n*w
    if not terms:
        return Fraction(0)
    exponent=max(terms)
    return Fraction(sum(n<<(exponent-k) for k,n in terms.items()), 1<<exponent)


class Staircase:
    def __init__(self,base,actual,direction):
        self.base=base
        self.actual=actual
        self.direction=direction
        self.target2=dyadic_dot(actual,actual)
        self.direction2=dyadic_dot(direction,direction)
        assert self.target2==self.direction2 and self.target2>=Fraction(1,10000)
        self.lo=self.target2*Fraction(9,10)**2
        self.hi=self.target2*Fraction(11,10)**2
        self.cache={}

    def at(self,k):
        if k not in self.cache:
            v=move(self.base,self.direction,k)
            self.cache[k]=(dyadic_dot(v,v),dyadic_dot(v,self.direction),dyadic_dot(v,self.actual))
        return self.cache[k]

    def first(self,predicate,lo=0,hi=HI):
        end=hi+1
        while lo<end:
            mid=(lo+end)//2
            if predicate(self.at(mid)[0]):end=mid
            else:lo=mid+1
        return lo

    def window(self,lo,hi):
        return self.first(lambda n:n>=lo),self.first(lambda n:n>hi)-1

    def angle(self,k):
        n,d,_=self.at(k)
        return n>0 and d>=0 and d*d>=ANGLE*n*self.direction2

    def info(self,k):
        n,d,e=self.at(k)
        cos=lambda v: float(v)/math.sqrt(float(n*self.direction2)) if n else None
        return dict(rank=k,scale=float(scalar(k)),norm=math.sqrt(float(n)),norm2=str(n),
            directional_cosine=cos(d),source_cosine=cos(e),angle=self.angle(k),amplitude=self.lo<=n<=self.hi)


def proof(base,actual,rotated,old_ranks):
    q=Staircase(base,actual,rotated)
    lo,hi=q.window(q.lo,q.hi)
    relaxed_lo=q.lo*Fraction(998,1000)**2
    relaxed_hi=q.hi*Fraction(1002,1000)**2
    rlo,rhi=q.window(relaxed_lo,relaxed_hi)
    checked={0,HI,*old_ranks}
    for a,b in ((lo,hi),(rlo,rhi)):
        if a<=HI:assert q.at(a)[0]>=(q.lo if (a,b)==(lo,hi) else relaxed_lo)
        checked.update(k for k in (a-1,a,b,b+1) if 0<=k<=HI)
    below_tail=q.at(HI)[0]>relaxed_hi
    status='unresolved'
    donor=None
    amplitude=None
    rejected=[]; open_intervals=[]
    if lo>hi:
        status='amplitude_gap' if rlo>rhi and below_tail else 'amplitude_gap_nominal_only'
    else:
        cut=q.first(lambda n:n>=q.target2,lo,hi)
        nominees={k for k in (lo,hi,cut,cut-1,(lo+hi)//2,*old_ranks) if lo<=k<=hi}
        amplitude=min(nominees,key=lambda k:(abs(math.sqrt(float(q.at(k)[0]))-math.sqrt(float(q.target2))),k))
        checked.update(nominees)
        found=sorted((k for k in nominees if q.angle(k)),key=lambda k:(abs(q.at(k)[0]-q.target2),k))
        if found:
            donor=found[0]
        else:
            queue=deque([(lo,hi)])
            for _ in range(96):
                if not queue:break
                a,b=queue.popleft();n=q.at(a)[0];d=q.at(b)[1]
                checked.update((a,b))
                if d*d<ANGLE*n*q.direction2:
                    rejected.append([a,b]);continue
                mid=(a+b)//2;checked.add(mid)
                if q.angle(mid):donor=mid;break
                if a==b:
                    rejected.append([a,b]);continue
                queue.extend(((a,mid),(mid+1,b)))
            open_intervals=list(queue) if donor is None else []
        status='directional_witness' if donor is not None else 'amplitude_witness_direction_unresolved' if open_intervals or not below_tail else 'amplitude_witness_angle_gap'
        if status=='amplitude_witness_angle_gap':
            nxt=lo
            for a,b in sorted(rejected):
                assert a==nxt and (q.at(b)[1]**2 < ANGLE*q.at(a)[0]*q.direction2 or (a==b and not q.angle(a)))
                nxt=b+1
            assert nxt==hi+1
    # Check boundary neighbors on exact dyadic comparisons, independent of the search order.
    for a,b,l,h in ((lo,hi,q.lo,q.hi),(rlo,rhi,relaxed_lo,relaxed_hi)):
        if 0<a<=HI+1:assert q.at(a-1)[0]<l
        if a<=HI:assert q.at(a)[0]>=l
        if b>=0:assert q.at(b)[0]<=h
        if b<HI:assert q.at(b+1)[0]>h
    return dict(status=status,target2=str(q.target2),nominal2=[str(q.lo),str(q.hi)],
        amplitude_window=[lo,hi],relaxed_amplitude_window=[rlo,rhi],outside_cap_excluded=below_tail,
        amplitude=None if amplitude is None else q.info(amplitude),witness=None if donor is None else q.info(donor),
        no_angle_intervals=rejected,remaining_intervals=open_intervals, checked=[q.info(k) for k in sorted(checked)])


def validate_cuda(t,base,actual,rotated,result):
    r=t.as_tensor(base,device='cuda');d=t.as_tensor(rotated,device='cuda')
    target=t.as_tensor(actual,device='cuda').norm()
    verified=[]
    for rec in result['checked']:
        s=t.as_tensor(rec['scale'],device='cuda',dtype=t.float32)
        v=(r+d*s).to(t.bfloat16).float()-r
        cpu=move(base,rotated,rec['rank'])
        assert np.array_equal(v.cpu().numpy(),cpu)
        n=v.norm(); tol=t.where(target>=.01,.1*target,.01)
        verified.append(dict(rank=rec['rank'],native_norm=float(n),native_target=float(target),
                             amplitude=bool((n-target).abs()<=tol)))
    if result['status']=='directional_witness':
        matches=[r for r in verified if r['rank']==result['witness']['rank']]
        assert len(matches)==1
        result['native_directional_pass']=matches[0]['amplitude']
    else:
        result['native_directional_pass']=False
    return verified


def check_arithmetic():
    one=rank(1)
    cases=(
        ([1.,1.],[.015625,0.],[0.,.015625],'directional_witness'),
        ([32.,0.],[0.,.03125],[.03125,0.],'amplitude_gap'),
    )
    for base,actual,rotated,expected in cases:
        x,y,z=[np.array(v,dtype=np.float32) for v in (base,actual,rotated)]
        assert proof(x,y,z,[one])['status']==expected
