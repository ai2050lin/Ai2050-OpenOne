"""Necessary conditions from stored P4452 branch certificates. No fit or new measurement.

Supply prospective columns as row-id -> response *in the same input units*
after the common B29 divisor. The IDs align measurements, not predictions.
Any arbitrary scaling, new routing contract or branch nonlinearity invalidates
the column bound. The residual check instead accepts an additive correction
in the original score units. No result from this file proves feasibility.
"""
from fractions import Fraction as F

CAP = F(16)
EPS = F(1, 10)


def exact(x):
    if type(x) not in (F, int, str, float):
        raise TypeError('expected an exact number or a finite Python float')
    return F(x)


def weights(branch):
    t = {k: exact(x) for k, x in branch['target'].items()}
    p = {k: exact(x) for k, x in branch['guard'].items()}
    if not t or t.keys() & p.keys() or min([*t.values(), *p.values()]) <= 0:
        raise ValueError('positive coefficients and disjoint rows required')
    if (sum(t.values()), sum(p.values())) != (exact(branch['A']), exact(branch['B'])):
        raise ValueError('multiplier sums do not match')
    return {**t, **{k: -v for k, v in p.items()}}


def contrast(w, column):
    if not w.keys() <= column.keys():
        raise ValueError('missing required row')
    return sum(a*exact(column[k]) for k, a in w.items())


def requirement(branch, columns=()):
    """Return lower bound on this branch norm under a column extension."""
    w = weights(branch)
    mass = exact(branch['A']) - EPS*exact(branch['B'])
    d = exact(branch['d'])
    if mass <= 0 or d <= 0:
        raise ValueError('use only positive nondegenerate certificates')
    for col in columns:
        d = max(d, abs(contrast(w, col)))
    return mass / d


def screen(branches, first=(), second=()):
    """Exact exclusion only when even the lower bound exceeds the shared cap."""
    a, b = branches
    costs = requirement(a, first), requirement(b, second)
    return dict(bounds=costs, lower=sum(costs), excluded=sum(costs) > CAP)


def first_only_threshold(branches):
    """Necessary max contrast with no change in the second branch."""
    a, b = branches
    spare = CAP - requirement(b)
    if spare <= 0:
        raise ValueError('no budget left for first branch')
    requirement(a)
    return (exact(a['A'])-EPS*exact(a['B'])) / spare


def residual_screen(branch, increments):
    """Exclude a given additive score correction even with full original budget."""
    requirement(branch)
    gap = exact(branch['A'])-EPS*exact(branch['B'])-CAP*exact(branch['d'])
    achieved = contrast(weights(branch), increments)
    return dict(required=gap, actual=achieved, excluded=achieved < gap)
