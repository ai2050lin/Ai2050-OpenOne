"""P4451 exact audit of the frozen clipping comparison. Pure arithmetic.
No row labels enter the prediction function. The group labels are for auditing
the assignment contract, which is stronger than the output constraints.
"""
from fractions import Fraction as F
from collections import Counter
import numpy as np
from p4441_write_bounds import _lift

CAP=F(16)
EPS=F(1,10)
METHODS=('raw','single_clip','split_clip')
GROUPS={0:'target',1:'other_part',2:'whole',4:'other_named',8:'anonymous'}


def need(test,reason):
    if not test:
        raise ValueError(reason)


def predict(x,v,scale,clip):
    """Exact per-row branch scores, raw minimum, and final output."""
    a,d=_lift(x)
    b,e=_lift(v)
    scale=F(scale)
    factor=scale/(d*e)
    scores=[[n*factor for n in row] for row in a@b.T]
    raw=[min(row) for row in scores]
    final=[max(F(0),t) if clip else t for t in raw]
    norms=[sum(abs(int(n)) for n in row)*scale/e for row in b]
    return scores,raw,final,norms


def check_dual(x,code,method,proof):
    """Recheck every upper bound using one exact integer matrix and a
    shared denominator for both families of Lagrange multipliers."""
    raw=method=='raw'
    k=2 if method=='split_clip' else 1
    ai,bi=proof['alpha'],proof['beta']
    need(ai.shape==((4,) if raw else (k,4)) and bi.shape==(244,), 'dual shape')
    need(np.min(ai)>=0 and np.max(ai)>0 and (raw or np.min(bi)>=0),'dual signs')
    a,d=_lift(x)
    multipliers,_=_lift(np.r_[ai.ravel(),bi])
    alpha=multipliers[:4*k].reshape(k,4)
    beta=multipliers[4*k:]
    offsets=([code>0] if k==1 else [np.isin(code,(1,2)),np.isin(code,(4,8))])
    offset=worst=0
    for row,mask in zip(alpha,offsets,strict=True):
        size=int(mask.sum())
        residual=row@a[code==0]-beta[offset:offset+size]@a[mask]
        offset+=size
        worst=max(worst,max(abs(z) for z in residual))
    need(offset==244,'wrong role split')
    return F(160*worst+d*sum(map(abs,beta)),10*d*sum(alpha.flat))


def audit_method(x,code,method,record,proof):
    need(method in METHODS,'method')
    raw=method=='raw'
    k=2 if method=='split_clip' else 1
    need(proof['v'].shape==((x.shape[1],) if raw else (k,x.shape[1])),'input width')
    need(set(proof)=={'v','alpha','beta'} and all(np.isfinite(y).all() for y in proof.values()),'coefficients')
    scale=F(record['scale'])
    need(0<=scale<=1,'certificate scale')
    scores,pre,final,norms=predict(x,proof['v'].reshape(k,-1),scale,not raw)
    targets=[j for j,c in enumerate(code) if not c]
    guards=[j for j,c in enumerate(code) if c]
    need(len(targets)==4 and len(guards)==244,'row counts')
    assigned=[scores[j][int(k==2 and code[j] in (4,8))] for j in guards]
    spill=max(map(abs,assigned)) if raw else max([F(0),*assigned])
    lower=min(final[j] for j in targets)
    upper=check_dual(x,code,method,proof)
    need((lower,upper,sum(norms),spill)==tuple(F(record[key]) for key in ('lower','upper','norm','guarded')),
         'recomputed bounds differ from proposal')
    need(0<=lower<=upper and sum(norms)<=CAP and spill<=EPS,'invalid proof')
    label='witness' if lower>=1 else 'excluded' if upper<1 else 'unresolved'
    need(record['status']==label and max(abs(final[j]) for j in guards)<=EPS,'status or output guard')
    group={}
    for c,g in GROUPS.items():
        if not c:continue
        ii=[j for j in guards if code[j]==c]
        group[g]=dict(rows=len(ii),negative=sum(pre[j]<0 for j in ii),
            negative_beyond_limit=sum(pre[j]<-EPS for j in ii),
            raw_abs_violations=sum(abs(pre[j])>EPS for j in ii),
            raw_min=str(min(pre[j] for j in ii)),raw_abs_peak=str(max(abs(pre[j]) for j in ii)),
            final_peak=str(max(abs(final[j]) for j in ii)),
            branch_abs_violations=[sum(abs(scores[j][b])>EPS for j in ii) for b in range(k)])
    stat=dict(gain=record,groups=group,branch_norms=list(map(str,norms)),
              parameters=int(proof['v'].size),nonzero=int(np.count_nonzero(proof['v'])) if scale else 0,
              negative_beyond_limit=sum(y < -EPS for j,y in enumerate(pre) if code[j]),
              raw_abs_peak=str(max(abs(pre[j]) for j in guards)),
              final_abs_peak=str(max(abs(final[j]) for j in guards)))
    outputs=[dict(branches=list(map(str,z)),signed_min=str(a),final=str(b))
             for z,a,b in zip(scores,pre,final,strict=True)]
    return stat,outputs


def decision(stats):
    # Every feasible raw signed solution yields a feasible clipped score.
    need(F(stats['raw']['gain']['lower'])<=F(stats['single_clip']['gain']['upper']),'raw vs clip')
    a,b=(stats[m]['gain']['status'] for m in METHODS[1:])
    if a=='witness':
        return 'single_suffices'
    if b=='excluded':
        return 'split_excluded'
    if a=='excluded' and b=='witness':
        return 'split_advantage'
    return 'unresolved'


def summary(results):
    ids=[q['case_id'] for q in results]
    need(len(set(ids))==len(ids)>0,'duplicate results')
    groups={}
    for method in METHODS:
        seq=[x['methods'][method] for x in results]
        winners=[s for s in seq if s['gain']['status']=='witness']
        groups[method]=dict(counts=dict(Counter(s['gain']['status'] for s in seq)),
              winners_with_negative_excess=sum(s['negative_beyond_limit']>0 for s in winners),
              negative_excess_on_winning_guards=sum(s['negative_beyond_limit'] for s in winners),
              winning_guard_rows=244*len(winners))
    focus={q['case_id']:q['decision'] for q in results if q['site']=='b29' and q['noun']=='watermelon'}
    return dict(cases=len(ids),methods=groups,decisions=dict(Counter(q['decision'] for q in results)),
                primary=focus,shared_advantage=len(focus)==2 and set(focus.values())=={'split_advantage'})
