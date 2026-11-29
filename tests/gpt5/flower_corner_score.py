"""Prespecified superiority and equivalence tests on whole families."""
import numpy as np
from flower_missing_corner import NEW,BASELINES

ARMS=(*NEW,*BASELINES)
COMPARATORS=('genus','frame','minus_genus','minus_epithet')


def averages(rows):
    fam={}
    for r in rows:fam.setdefault(r['family'],[]).append(r)
    return {a:{m:float(np.mean([np.mean([r['scores'][a][m] for r in v]) for v in fam.values()]))
               for m in ('kl','rmse','hit','inclusive','probability','rank')} for a in ARMS} if fam else {}


def assess(rows,native):
    fam=sorted({r['family'] for r in rows})
    assert len(rows)==384 and len(fam)==24 and all(sum(r['family']==f for r in rows)==16 for f in fam)
    totals=averages(rows);frames={str(f+1):averages([r for r in rows if r['frame']==f]) for f in range(2,6)}
    draw=np.random.default_rng(3240).integers(0,24,(10000,24))
    sup={};equiv={}
    for m in ('kl','rmse','hit'):
        means={a:np.array([np.mean([r['scores'][a][m] for r in rows if r['family']==f]) for f in fam]) for a in ARMS}
        sign=1 if m=='hit' else -1
        sup[m]={}
        for a in COMPARATORS:
            delta=sign*(means['add']-means[a]);low=float(np.quantile(delta[draw].mean(1),.05/4))
            gain=float(delta.mean()/means[a].mean())
            every=all(sign*(v['add'][m]-v[a][m])>0 for v in frames.values())
            sup[m][a]=dict(delta=float(delta.mean()),lower=low,relative=gain,all_frames=every,passed=bool(native and every and low>0 and (m=='hit' or gain>=.05)))
        left=means['add'][draw].mean(1);right=means['same'][draw].mean(1)
        def effect(x,y):return x-y if m=='hit' else x/y
        est=effect(means['add'].mean(),means['same'].mean())
        lo,hi=np.quantile(effect(left,right),(.025,.975)).tolist()
        frame=[effect(v['add'][m],v['same'][m]) for v in frames.values()]
        a,b=(-.02,.02) if m=='hit' else (.95,1.05)
        equiv[m]=dict(estimate=float(est),ci=[lo,hi],frames=frame,bounds=[a,b],passed=bool(native and a<=lo and hi<=b and min(frame)>=a and max(frame)<=b))
    groups={}
    for k in ('changed','ties','correct','wrong','strict_pair','genus_better','misplaced_better','same_better'):
        group=[r for r in rows if r[k]]
        counts=[len({r['family'] for r in group if r['frame']==f}) for f in range(2,6)]
        groups[k]=dict(n=len(group),families=len({r['family'] for r in group}),frame_families=counts,arms=averages(group),
                       hits={a:sum(r['scores'][a]['hit'] for r in group) for a in ARMS},change_gate=min(counts)>=8 if k=='changed' else None)
    return dict(targets=384,families=24,totals=totals,frames=frames,superiority=sup,equivalence=equiv,
                superiority_gate={m:all(z['passed'] for z in s.values()) for m,s in sup.items()},
                native_gate=native,hits={a:sum(r['scores'][a]['hit'] for r in rows) for a in ARMS},groups=groups,external_families=0,required=24)
