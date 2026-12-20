"""Exact single-column tests for a last, untied linear map + RMSNorm + biasless head.

No model, tokenizer, file or data-set access. Scores are pre-RMS numerators,
never grouped or normalized logits. Arithmetic on the supplied numbers is exact.
Numerical execution of a real model needs a separate BF16 replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from bisect import bisect_right

def number(x):
    if isinstance(x,(bool,str,bytes)):
        raise TypeError('expected a finite numeric value')
    # Use Python integers throughout, even for fixed-width NumPy scalars.
    if hasattr(x,'as_integer_ratio'):
        n,d=x.as_integer_ratio()
        return F(int(n),int(d))
    y=F(x)
    return F(int(y.numerator),int(y.denominator))

@dataclass(frozen=True)
class Side:
    edge:F
    row:int
    rival:int

@dataclass(frozen=True)
class Window:
    low:Side|None=None
    high:Side|None=None
    impossible:tuple|None=None

    @property
    def feasible(self):
        return self.impossible is None and (
            self.low is None or self.high is None or self.low.edge < self.high.edge)

    def accepts(self,delta):
        x=number(delta)
        return (self.feasible and (self.low is None or x>self.low.edge)
                and (self.high is None or x<self.high.edge))

    def example(self):
        if not self.feasible:
            return None
        if self.accepts(0):
            return F(0)
        if self.low is None:
            return self.high.edge-1
        if self.high is None:
            return self.low.edge+1
        return (self.low.edge+self.high.edge)/2

def strict_window(constraints):
    """Intersect a+b*t>0 exactly, retaining at most two blocking comparisons."""
    lo=hi=dead=None
    count=0
    for row,rival,a,b in constraints:
        count+=1
        a,b=number(a),number(b)
        if not b:
            if a<=0 and dead is None:
                dead=(row,rival)
        elif b>0:
            v=-a/b
            if lo is None or v>lo.edge:
                lo=Side(v,row,rival)
        else:
            v=-a/b
            if hi is None or v<hi.edge:
                hi=Side(v,row,rival)
    if count==0:
        raise ValueError('no comparisons')
    return Window(lo,hi,dead)

def token_window(rows,head_slope):
    """One scalar delta shared by every row and competitor.

    rows: iterable of (pre-RMS numerators, fixed z_j, required token index).
    For D[d,j] += delta, head_slope[k] = unembed[k,d] * rms_gain[d].
    Supply all token rows including non-colours for a full-vocabulary statement.
    For a column direction u, use head_slope = unembed @ (rms_gain * u).
    """
    slope=tuple(map(number,head_slope))
    if len(slope)<2:
        raise ValueError('need a competing token')
    def constraints():
        for i,(raw,z,want) in enumerate(rows):
            if (len(raw)!=len(slope) or type(want) is not int or not 0<=want<len(slope)):
                raise ValueError('token set or required token is invalid')
            z=number(z)
            x=number(raw[want])
            for k,w in enumerate(slope):
                if k!=want:
                    yield i,k,x-number(raw[k]),z*(slope[want]-w)
    return strict_window(constraints())

@dataclass(frozen=True)
class Extreme:
    target:object
    sign:int
    weak:F
    strongest_other:F
    weak_row:int
    strongest_row:int|None

    def coefficient(self):
        """A witness for competition of two raw tokens only."""
        return F(2*self.sign)/(self.weak+self.strongest_other)

def endpoints(keys,gaps,activation):
    """At most two individually selectable identities for one shared column.

    All rows have the same original exact winning token o, same desired token n.
    gaps[i] is the positive old-minus-new score numerator for that row.
    Only pairwise competition is tested. Rows of each identity must all pass.
    """
    scores=[]
    for key,g,z in zip(keys,gaps,activation,strict=True):
        g=number(g)
        if g<=0:
            raise ValueError('initial gap must be strictly positive')
        scores.append((key,number(z)/g))
    if len({k for k,_ in scores})<2:
        raise ValueError('need two or more distinct identities')
    found=[]
    for sign in (1,-1):
        # Only the owner of the largest positive signed score can win.
        owner=max(scores,key=lambda x:sign*x[1])[0]
        weak,i=min((sign*r,i) for i,(k,r) in enumerate(scores) if k==owner)
        other,j=max((sign*r,i) for i,(k,r) in enumerate(scores) if k!=owner)
        if weak>max(F(0),other):
            found.append(Extreme(owner,sign,weak,max(other,F(0)),i,j if other>0 else None))
    return tuple(found)

def sign_gate(left,right):
    """Necessary sign test for reusing a column in two reverse edits.

    left/right map an exact baseline token id to this column's activations on
    the corresponding paraphrases. The desired new token must be fixed.
    Different old tokens may need different orientations. Never pool them.
    """
    common=sorted(left.keys() & right.keys())
    if not common:
        return 'not_comparable'
    for old in common:
        a,b=list(map(number,left[old])),list(map(number,right[old]))
        if not a or not b:
            raise ValueError('missing paraphrases')
        if not (min(a)>0>max(b) or min(b)>0>max(a)):
            return 'excluded'
    return 'not_excluded'

@lru_cache(maxsize=1)
def bf16_numbers():
    """All distinct finite bfloat16 values, not including duplicate negative zero."""
    positive=[]
    for bits in range(1,0x7f80):
        exp,mantissa=divmod(bits,128)
        val=F(mantissa,2**133) if not exp else (128+mantissa)*F(2)**(exp-134)
        positive.append(val)
    return tuple([-x for x in reversed(positive)]+[F(0)]+positive)

def weight_candidate(window,stored):
    """A representable NEW stored coefficient or None. Not a BF16 execution guarantee."""
    w=number(stored)
    grid=bf16_numbers()
    if grid[bisect_right(grid,w)-1]!=w:
        raise ValueError('base parameter is not finite BF16')
    if not window.feasible:
        return None
    if window.accepts(0):
        return w
    if window.low is not None and window.low.edge>=0:
        idx=bisect_right(grid,w+window.low.edge)
        if idx==len(grid):
            return None
        candidate=grid[idx]
    else:
        # Symmetry of the grid gives a strict predecessor, including negatives.
        idx=bisect_right(grid,-w-window.high.edge)
        if idx==len(grid):
            return None
        candidate=-grid[idx]
    return candidate if window.accepts(candidate-w) else None

def two_column_margin(target,query):
    """Constructed two-logit comparison. No inference about a learned network."""
    if any(type(i) is not int or i<1 for i in (target,query)):
        raise ValueError('indices start at one')
    # z(q)=(q,q^2), initial new minus old = -1; edit only two entries.
    return F(4*target*query-2*query*query,2*target*target-1)-1
