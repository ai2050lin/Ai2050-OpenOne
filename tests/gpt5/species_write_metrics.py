"""Family-level comparisons of absolute write and vocabulary predictions."""
import numpy as np
from species_write_transfer import ARMS

MEASURES=('kl','rmse','probability','rank','hit','inclusive')


def average(group):
    families={}
    for r in group:
        families.setdefault(r['family'],[]).append(r)
    return {a:{m:float(np.mean([np.mean([r['scores'][a][m] for r in v]) for v in families.values()]))
               for m in MEASURES} for a in ARMS} if families else {}


def summarize(rows,native_gate):
    families=sorted({r['family'] for r in rows})
    assert len(rows)==384 and len(families)==24 and all(sum(r['family']==f for r in rows)==16 for f in families)
    tot=average(rows)
    frames={str(f+1):average([r for r in rows if r['frame']==f]) for f in range(2,6)}
    draws=np.random.default_rng(3239).integers(0,24,(10000,24))
    tests={}
    for m in ('kl','rmse','hit'):
        tests[m]={}
        sign=1 if m=='hit' else -1
        for arm in ARMS[1:]:
            delta=np.asarray([np.mean([sign*(r['scores']['same'][m]-r['scores'][arm][m]) for r in rows if r['family']==f]) for f in families])
            low=float(np.quantile(delta[draws].mean(1),.05/5))
            relative=float(delta.mean()/tot[arm][m]) if tot[arm][m] else None
            all_frames=all(sign*(v['same'][m]-v[arm][m])>0 for v in frames.values())
            tests[m][arm]=dict(delta=float(delta.mean()),lower=low,relative=relative,four_frames=all_frames,
                               passed=bool(native_gate and low>0 and all_frames and (m=='hit' or relative is not None and relative>=.05)))
    subsets={}
    for k in ('changed','ties','correct','wrong','strict_pair','opposite_genus','opposite_epithet','opposite_frame'):
        group=[r for r in rows if r[k]]
        counts=[len({r['family'] for r in group if r['frame']==f}) for f in range(2,6)]
        subsets[k]=dict(n=len(group),families=len({r['family'] for r in group}),frame_families=counts,
                    enough=min(counts)>=8 if k=='changed' else None,arms=average(group),
                    hits={a:sum(r['scores'][a]['hit'] for r in group) for a in ARMS})
    return dict(n=len(rows),families=24,totals=tot,frames=frames,tests=tests,subsets=subsets,
                gates={m:all(t['passed'] for t in v.values()) for m,v in tests.items()},native_gate=native_gate,
                external=0,external_required=24,hits={a:sum(r['scores'][a]['hit'] for r in rows) for a in ARMS})
