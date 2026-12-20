"""Consequences of a given local linear bound. Pure exact scalar algebra.
No files, observed inputs, models, or archive operations. Upper bounds only.
"""
from fractions import Fraction as F


def _fraction(x):
    if not isinstance(x,(F,int,str)) or isinstance(x,bool):
        raise TypeError("supply exact integers or fractions, not a rounded preview")
    return F(x)


def necessary(upper, budget=16, leak='1/10'):
    """For G(budget,leak) <= upper, target threshold 1, same scale & constraints.
    The two one-sided requirements apply separately, holding the other limit fixed.
    No feasibility claim. An upper bound of zero excludes all finite linear changes.
    """
    u,b,e=map(_fraction,(upper,budget,leak))
    if not (0<=u<1 and b>0 and 0<e<1):
        raise ValueError('invalid upper bound or positive reference limits')
    return dict(budget_if_leak_fixed=b/u if u else None,
                leak_if_budget_fixed=e/u if u else None,
                common_multiplier=1/u if u else None,
                uniform_correction=e*(1-u)/(e+u))


def ruled_out(upper, budget_ratio=1, leak_ratio=1, target_correction=0, guard_correction=0,
               leak='1/10'):
    """True strictly rules out the full proposal. False is inconclusive.

    Corrections are measured in the original target units. A proposal claiming
    min(Tv+r)>=1, max|Pv+r|<=leak*leak_ratio must obey
    1-target_correction <= upper * max(budget_ratio,leak_ratio+guard_correction/leak).
    """
    u,b,h,t,p,e=map(_fraction,(upper,budget_ratio,leak_ratio,target_correction,guard_correction,leak))
    if not (0<=u<1 and min(b,h,t,p)>=0 and 0<e<1):
        raise ValueError('invalid bound, ratio or correction')
    return 1-t>u*max(b,h+p/e)
