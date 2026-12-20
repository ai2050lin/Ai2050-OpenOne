"""Local single-matrix write selectivity. Pure math, no model or data access.

For real matrices T (targets) and P (protected rows), bound the best possible
minimum signed local gain for ||v||_1 <= budget, ||Pv||_infinity <= leak.
No centering, intercept, thresholding or per-example normalisation is used.
The optimiser proposes witnesses. Verification recomputes exact rational
bounds for the supplied float64 inputs, independently of solver tolerances.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np
from scipy.optimize import linprog

def _array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError('expected a nonempty finite array')
    return a

def _inputs(target, protect, budget, leak):
    t, p = _array(target, 2), _array(protect, 2)
    if t.shape[1] != p.shape[1]:
        raise ValueError('columns disagree')
    if not math.isfinite(budget) or not math.isfinite(leak) or budget < 0 or leak < 0:
        raise ValueError('budget and leak must be finite and nonnegative')
    return t, p, F(budget), F(leak)

def _lift(a):
    # Every binary64 entry is a dyadic rational. A common denominator is
    # the largest power of two in the denominators. Python integers avoid overflow.
    pairs = [float(x).as_integer_ratio() for x in a.flat]
    d = max(q for _, q in pairs)
    return np.asarray([n * (d // q) for n, q in pairs], dtype=object).reshape(a.shape), d

def _linf(v):
    return max(abs(x) for x in v)

@dataclass(frozen=True)
class Interval:
    lower: F
    upper: F
    scale: F
    guarded: F
    norm: F

    def decision(self, minimum=1):
        if self.lower >= minimum:
            return 'witness'
        if self.upper < minimum:
            return 'excluded'
        return 'unresolved'

    def record(self):
        # Fractions, not their rounded previews, determine the classification.
        return dict(lower=str(self.lower), upper=str(self.upper), scale=str(self.scale),
                    guarded=str(self.guarded), norm=str(self.norm),
                    preview=[float(self.lower), float(self.upper)], status=self.decision())

def verify(target, protect, v, alpha, beta, budget, leak):
    """Check both certificates. Raw alpha and beta share a normaliser sum(alpha).

    The exact feasible primal vector is scale*v. For any non-negative
    alpha with positive sum and any signed beta the dual bound follows
    from Holder's inequality, even for a non-optimal solver return.
    """
    t, p, b, e = _inputs(target, protect, budget, leak)
    v, alpha, beta = [_array(x, 1) for x in (v, alpha, beta)]
    if (len(v), len(alpha), len(beta)) != (t.shape[1], len(t), len(p)):
        raise ValueError('witness lengths do not agree with rows and columns')
    if np.any(alpha < 0) or not np.any(alpha > 0):
        raise ValueError('nonnegative target weights with positive sum required')
    ti, td = _lift(t)
    pi, pd = _lift(p)
    vi, vd = _lift(v)
    ai, ad = _lift(alpha)
    bi, bd = _lift(beta)
    norm = F(sum(abs(k) for k in vi), vd)
    spill = F(_linf(pi @ vi), pd*vd)
    weak = F(min(ti @ vi), td*vd)
    scale = min(F(1), b/norm if norm else F(1), e/spill if spill else F(1))
    if weak <= 0:
        scale = F(0)
    lower = weak*scale
    denom = max(td*ad, pd*bd)
    residual = (ti.T @ ai)*(denom//(td*ad)) - (pi.T @ bi)*(denom//(pd*bd))
    upper = (b*F(_linf(residual), denom) + e*F(sum(abs(k) for k in bi), bd))/F(sum(ai), ad)
    if lower > upper or norm*scale > b or spill*scale > e:
        raise ArithmeticError('inconsistent certificates')
    return Interval(lower, upper, scale, spill*scale, norm*scale)

def evaluate_fixed(target, protect, v, scale):
    """No refitting, translation, or rescaling on the evaluation fold."""
    t, p, _, _ = _inputs(target, protect, 1, 0)
    x = _array(v, 1)
    scale = F(scale)
    if len(x) != t.shape[1] or scale < 0:
        raise ValueError('invalid fixed witness')
    ti, td = _lift(t)
    pi, pd = _lift(p)
    vi, vd = _lift(x)
    products = pi @ vi
    return (F(min(ti @ vi), td*vd)*scale,
            F(_linf(products), pd*vd)*scale, int(np.argmax(abs(products))))

def solve(target, protect, budget=16, leak=F(1, 10)):
    """One LP, returning checkable primal and dual arrays. Fail closed on solver failure."""
    t, p, b, e = _inputs(target, protect, budget, leak)
    d, n, m = t.shape[1], len(t), len(p)
    # v = positive - negative. Last variable is the minimum signed target response.
    signed = np.vstack([-t, p, -p])
    A = np.zeros((n+2*m+1, 2*d+1))
    A[:-1,:d], A[:-1,d:2*d] = signed, -signed
    A[:n,-1] = 1
    A[-1,:-1] = 1
    limits = np.r_[np.zeros(n), np.full(2*m, float(e)), float(b)]
    objective = np.zeros(2*d+1)
    objective[-1] = -1
    sol = linprog(objective, A_ub=A, b_ub=limits, method='highs',
                  bounds=[(0, None)]*(2*d)+[(None,None)],
                  options=dict(time_limit=45, primal_feasibility_tolerance=1e-9,
                               dual_feasibility_tolerance=1e-9))
    if not sol.success:
        raise RuntimeError('No verified LP result: '+str(sol.message))
    v = sol.x[:d]-sol.x[d:2*d]
    dual = -sol.ineqlin.marginals
    alpha = np.maximum(dual[:n], 0)
    beta = dual[n:n+m]-dual[n+m:n+2*m]
    proof = verify(t, p, v, alpha, beta, b, e)
    return proof, dict(v=v, alpha=alpha, beta=beta)

def best_coordinate(target, protect, budget=16, leak=F(1, 10)):
    """Exact best one-coordinate lower bound (tie break by lowest column)."""
    t, p, b, e = _inputs(target, protect, budget, leak)
    lo, hi = t.min(0), t.max(0)
    guard = np.max(abs(p), axis=0)
    best = (F(0), 0, F(0))
    for j in range(t.shape[1]):
        radius = min(b, e/F(float(guard[j]))) if guard[j] else b
        value = F(float(max(lo[j], -hi[j])))*radius
        if value > best[0]:
            best = value, j, (radius if lo[j] > 0 else -radius)
    return best

def rank_floor(n, epsilon):
    """Necessary rank for n different local queries and n separate local edits."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1 or not 0 <= epsilon <= 1:
        raise ValueError('positive integer n and tolerance between zero and one required')
    return math.ceil(F(n)/(1+(n-1)*F(epsilon)**2))
