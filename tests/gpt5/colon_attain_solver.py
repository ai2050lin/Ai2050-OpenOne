"""Ordered FP32 scalar search and independently checkable conservative local certificates."""
from collections import deque
import numpy as np

MAX_RANK=0x3f800000
PAD=.002
COS_PAD=.003

def scalar(k):
    return np.uint32(k).view(np.float32)
def rank(s):
    return int(np.float32(s).view(np.uint32))
def rounded(x):
    bits=x.view(np.uint32)
    return ((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
def move(base,d,k):
    return np.subtract(rounded(np.add(base,np.multiply(d,scalar(k),dtype=np.float32),dtype=np.float32)),base,dtype=np.float32)

class Ray:
    def __init__(self,r,d,tau):
        self.r=r;self.d=d;self.tau=float(tau)
        self.dd=d.astype(np.float64);self.norm=float(np.linalg.norm(self.dd))
        self.tol=.1*self.tau if self.tau>=.01 else .01
        self.low=max(0.,self.tau-self.tol);self.high=self.tau+self.tol
        self.cache={}
    def evaluate(self,k):
        if k not in self.cache:
            y=move(self.r,self.d,k).astype(np.float64)
            self.cache[k]=(float(np.linalg.norm(y)),float(np.dot(y,self.dd)))
        return self.cache[k]
    def cosine(self,k):
        n,dot=self.evaluate(k);return dot/max(n*self.norm,1e-20)
    def first(self,left,right,predicate):
        high=right+1
        while left<high:
            mid=(left+high)//2
            if predicate(self.evaluate(mid)[0]):high=mid
            else:left=mid+1
        return left
    def info(self,k):
        n,_=self.evaluate(k);return dict(k=k,s=float(scalar(k)),length=n,cos=self.cosine(k))
    def safe(self,k):
        n,_=self.evaluate(k)
        within=(n*(1+PAD)<=self.norm*(1-PAD)+2e-5 or np.array_equal(move(self.r,self.d,k),self.d))
        return (within and self.low<=n*(1-PAD) and n*(1+PAD)<=self.high and
                (self.tau<.01 or self.cosine(k)>=.95+COS_PAD))
    def bound(self,lo,hi):
        # Every d_i * y_i is nonnegative and nondecreasing, as is ||y||.
        n=self.evaluate(lo)[0];dot=self.evaluate(hi)[1]
        return dot/max(n*self.norm,1e-20)+COS_PAD
    def search(self,old=None,lo=0,hi=MAX_RANK,budget=96):
        start=self.first(lo,hi,lambda n:n>=self.low/(1+PAD))
        stop=self.first(lo,hi,lambda n:n>self.high/(1-PAD))-1
        edge=[self.info(k) for k in sorted({start-1,start,stop,stop+1}) if lo<=k<=hi]
        result=dict(band=[self.low,self.high],bracket=[start,stop],edges=edge,cover=[],witness=None)
        if start>stop:return result|dict(status='impossible-amplitude')
        center=self.first(start,stop,lambda n:n>=self.tau)
        work=deque([(start,stop)])
        candidates=[center-1,center,start,stop,(start+stop)//2]
        if old is not None:candidates.insert(0,old)
        for k in candidates:
            if start<=k<=stop and self.safe(k):
                return result|dict(status='witness',witness=self.info(k))
        for _ in range(budget):
            if not work:break
            l,h=work.popleft();upper=self.bound(l,h)
            if self.tau>=.01 and upper<.95:
                result['cover'].append([l,h,upper]);continue
            mid=(l+h)//2
            if self.safe(mid):return result|dict(status='witness',witness=self.info(mid))
            if l==h:
                return result|dict(status='undecided')
            work.extend(((l,mid),(mid+1,h)))
        return result|dict(status='undecided' if work else 'impossible-angle')

def verify_certificate(ray,res,lo=0,hi=MAX_RANK):
    start,stop=res['bracket']
    if start<=hi:assert ray.evaluate(start)[0]>=ray.low/(1+PAD)
    if start>lo:assert ray.evaluate(start-1)[0]<ray.low/(1+PAD)
    if stop>=lo:assert ray.evaluate(stop)[0]<=ray.high/(1-PAD)
    if stop<hi:assert ray.evaluate(stop+1)[0]>ray.high/(1-PAD)
    if res['status']=='impossible-amplitude':assert start>stop
    if res['status']=='witness':assert ray.safe(res['witness']['k'])
    if res['status']=='impossible-angle':
        nxt=start
        for l,h,v in sorted(res['cover']):
            assert l==nxt and h>=l and ray.bound(l,h)==v and v<.95
            nxt=h+1
        assert nxt==stop+1

def bench():
    # Small scalar windows include both sides of an exactly representable BF16 tie.
    base=np.array([1.,1.,1.,1.],np.float32);d=np.array([1/128.,1/128.,1/128.,1/128.],np.float32)
    lo=rank(.5)-256;hi=rank(.5)+256;seen=set()
    for tau in (.0101,.015625):
        ray=Ray(base,d,tau);res=ray.search(lo=lo,hi=hi);verify_certificate(ray,res,lo,hi)
        true=[]
        for k in range(lo,hi+1):
            # Independent nearest-even decision at 1+half ULP, after a float32 addition.
            fp=np.float32(1)+np.float32(scalar(k)/np.float32(128))
            n=.015625 if fp>np.float32(1+1/256) else 0.
            assert ray.evaluate(k)[0]==n
            if ray.low<=n<=ray.high:true.append(k)
        assert bool(true)==(res['status']=='witness');seen.add(res['status'])
    assert seen=={'impossible-amplitude','witness'}
    # A two-coordinate staircase can have adequate length but a provably bad angle.
    ray=Ray(np.array([1.,2.],np.float32),np.array([1/128.,1/128.],np.float32),.015625)
    lo=rank(.98);hi=lo+500
    # Here only one coordinate can have moved in this whole small window.
    ray.tau=.01;ray.low=.007;ray.high=.012
    res=ray.search(lo=lo,hi=hi);verify_certificate(ray,res,lo,hi)
    assert res['status']=='impossible-angle' and all(ray.cosine(k)<.95 for k in range(lo,hi+1))
    return dict(enumerated=2*513+501,statuses=['amplitude gap','achievable','angle gap'])
