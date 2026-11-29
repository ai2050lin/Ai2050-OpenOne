"""Score full-vocabulary forecasts, retaining family membership, ties and failures."""
import numpy as np
from scipy.special import logsumexp

ARMS = ('own', 'peer', 'anchor', 'pre')
BLOCK = 16384


def describe(reference, prediction, token):
    r = reference.astype(np.float64)
    v = prediction.astype(np.float64)
    bins = [slice(i, i + BLOCK) for i in range(0, len(v), BLOCK)]
    zr = logsumexp([logsumexp(r[b]) for b in bins])
    zv = logsumexp([logsumexp(v[b]) for b in bins])
    divergence = sum(np.sum(np.exp(r[b] - zr) * (r[b] - v[b])) for b in bins) + zv - zr
    best = np.flatnonzero(v == v.max())
    return dict(kl=float(divergence), probability=float(np.exp(v[token] - zv)),
                rank=1 + int(np.count_nonzero(v > v[token])), token_ties=int(np.count_nonzero(v == v[token])),
                top=int(best[0]), top_ids=best.tolist(), hit=bool(best[0] == token), inclusive=bool(v[token] == v.max()))


def evaluate(rows, calibration):
    families = sorted({r['family'] for r in rows})
    assert len(families)==24 and len(rows)==192
    rng = np.random.default_rng(3238)
    draws = rng.integers(0, len(families), (10000, len(families)))
    def summary(group):
        by = {}
        for r in group:
            by.setdefault(r['family'], []).append(r)
        return {a:{m:float(np.mean([np.mean([r['scores'][a][m] for r in b]) for b in by.values()]))
                   for m in ('kl','probability','rank','hit','inclusive')} for a in ARMS} if by else {}
    totals = summary(rows)
    frames = {str(f+1):summary([r for r in rows if r['frame']==f]) for f in range(2,6)}
    native = all(calibration[r['ids'][1]]['eligible'] for r in rows)
    comparisons = {}
    for m in ('kl','hit'):
        tests = {}
        for arm in ARMS[1:]:
            sign = -1 if m=='kl' else 1
            family_delta = np.array([np.mean([sign*(r['scores']['own'][m]-r['scores'][arm][m]) for r in rows if r['family']==fam]) for fam in families])
            delta = float(family_delta.mean())
            lower = float(np.quantile(family_delta[draws].mean(1),.05/3))
            every = all(sign*(b['own'][m]-b[arm][m])>0 for b in frames.values())
            reduction = delta / totals[arm][m] if totals[arm][m] else None
            tests[arm] = dict(delta=delta,lower=lower,four_frames=every,relative=reduction,
                            passed=bool(native and every and lower>0 and (m=='hit' or reduction is not None and reduction>=.05)))
        comparisons[m] = tests
    subsets = {}
    for label in ('pair_changed','write_changed','ties','wrong_external','strict_match','opposite'):
        selected = [r for r in rows if r[label]]
        counts = [len({r['family'] for r in selected if r['frame']==f}) for f in range(2,6)]
        subsets[label] = dict(n=len(selected), families=len({r['family'] for r in selected}), frame_families=counts,
                              enough_change_families=min(counts)>=8 if label in ('pair_changed','write_changed') else None,
                              arms=summary(selected))
    return dict(n=len(rows),families=len(families),native_gate=native,eligible=sum(v['eligible'] for v in calibration.values()),
                target_eligible=sum(calibration[r['ids'][1]]['eligible'] for r in rows),
                left_eligible=sum(calibration[r['ids'][0]]['eligible'] for r in rows),
                totals=totals,frames=frames,comparisons=comparisons,subsets=subsets,
                kl_gate=all(v['passed'] for v in comparisons['kl'].values()),
                top_gate=all(v['passed'] for v in comparisons['hit'].values()),
                hits={a:sum(r['scores'][a]['hit'] for r in rows) for a in ARMS},external_families=0,external_required=24)
