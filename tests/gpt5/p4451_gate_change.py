"""Exact algebra for a hypothetical positive-part minimum readout.
No model, file or archive operations. This is *not* the frozen P4450 score.
"""
from fractions import Fraction as F


def exact(x):
    if isinstance(x,bool) or not isinstance(x,(F,int,str)):
        raise TypeError('use exact rational values')
    return F(x)


def vec(xs):
    vals=tuple(map(exact,xs))
    if not vals:
        raise ValueError('no branches')
    return vals


def output(x):
    return max(F(0),min(x))


def change(before,increments,epsilon='1/10',threshold=1):
    b,s=vec(before),vec(increments)
    e,h=exact(epsilon),exact(threshold)
    if len(b)!=len(s) or not 0<=e<h:
        raise ValueError('branch mismatch or invalid bounds')
    y=output(b)
    new=[u+v for u,v in zip(b,s,strict=True)]
    delta=output(new)-y
    weak=all(v>=y+h-u for u,v in zip(b,s,strict=True))
    floor=y<=e or all(v>=y-e-u for u,v in zip(b,s,strict=True))
    ceiling=any(v<=y+e-u for u,v in zip(b,s,strict=True))
    if weak!=(delta>=h) or (floor and ceiling)!=(abs(delta)<=e):
        raise ArithmeticError('inconsistent decision')
    return dict(before=y,after=output(new),change=delta,fresh=output(s),
                target=weak,guard=floor and ceiling,protected_for_all_bases=max(map(abs,s))<=e)


def endpoint_witness(increments):
    """The exact sup over arbitrary before-values is the max absolute branch shift."""
    s=vec(increments)
    size=max(map(abs,s))
    j=max(range(len(s)),key=lambda i:abs(s[i]))
    b=[3*size+2]*len(s)
    b[j]=size+1
    delta=change(b,s)['change']
    if delta!=s[j]:
        raise ArithmeticError('failed endpoint')
    return tuple(b),size


def required_negative(upper,epsilon='1/10'):
    """Necessary drift magnitude for a target >=1 under a one-sided guard.
    Assumes a *certified* signed two-sided maximum <= upper < 1 at the same
    budget. Strict input upper bounds yield strict output lower bounds.
    """
    u,e=exact(upper),exact(epsilon)
    if not 0<u<1 or not 0<e<1:
        raise ValueError('require a positive subthreshold upper and positive tolerance')
    return e/u
