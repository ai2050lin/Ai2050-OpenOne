"""Family-paired inference for additive native-coordinate forecast gains."""
from collections import Counter
import numpy as np

def evaluate(rows,gain,selection,parents,own_mse,peer_mse):
    families=sorted({e['family'] for e in rows})
    names=np.array([e['family'] for e in rows]);frames=np.array([e['frame'] for e in rows])
    by=np.stack([gain[names==f].mean(0) for f in families]);mean=by.mean(0);all_f=by.sum(1)
    bs=np.random.default_rng(3236).integers(len(by),size=(10000,len(by)))
    def lower(v,alpha):return float(np.quantile(v[bs].mean(1),alpha))
    def ratio(a,b):return float(a/b) if b>0 else None
    pos=float(np.maximum(mean,0).sum());neg=float(np.minimum(mean,0).sum());total=float(mean.sum())
    assert np.allclose(gain.sum(1),gain.shape[1]*(peer_mse-own_mse),atol=1e-9)
    stats={}
    for label,group in selection.items():
        units=group['top'];k=len(units)
        chosen=by[:,units].sum(1);rest=all_f-chosen;baseline=by[:,group['variance']].sum(1)
        near=group['nearest'];paired=lambda pairs:float(sum(mean[t]-mean[m] for t,m in pairs))
        near_own=by[:,[p[0] for p in near]].sum(1);near_ctrl=by[:,[p[1] for p in near]].sum(1)
        match_scores=np.array([sum(mean[m] for t,m in pairs) for pairs in group['matched']])
        random_scores=np.array([mean[ids].sum() for ids in group['random']])
        by_frame={}
        for w in range(2,6):
            x=gain[frames==w].mean(0);a=float(x[units].sum());v=float(x[group['variance']].sum())
            by_frame[str(w+1)]=dict(total=float(x.sum()),top=a,rest=float(x.sum()-a),variance=v,matched_gain=float(sum(x[t]-x[m] for t,m in near)))
        shares=[ratio(chosen.sum()-a,all_f.sum()-b) for a,b in zip(chosen,all_f)]
        shares=[s for s in shares if s is not None]
        avg=float(chosen.mean())
        stats[label]=dict(units=units,top=avg,net_share=ratio(avg,total),positive_share=ratio(np.maximum(mean[units],0).sum(),pos),
            top_positive=float(np.maximum(mean[units],0).sum()),top_negative=float(np.minimum(mean[units],0).sum()),
            rest=float(rest.mean()),top_lower=lower(chosen,.0125),majority_lower=lower(chosen-.5*all_f,.0125),rest_lower=lower(rest,.025),
            positive_edges=int(np.sum(gain[:,units].sum(1)>0)),positive_families=int(np.sum(chosen>0)),rest_positive_families=int(np.sum(rest>0)),
            min_loo_share=min(shares,default=None),max_loo_share=max(shares,default=None),
            largest_variance=float(baseline.mean()),variance_overlap=len(set(units)&set(group['variance'])),
            variance_lower=lower(chosen-baseline,.0125),nearest_count=len(near),unmatched=sorted(set(units)-{t for t,m in near}),
            nearest_left=float(near_own.mean()),nearest_control=float(near_ctrl.mean()),nearest_lower=lower(near_own-near_ctrl,.0125),
            matched_draw_capacity=dict(Counter(len(p) for p in group['matched'])),matched_min=min(len(p) for p in group['matched']),
            matched_difference_mean=float(np.mean([paired(p) for p in group['matched']])),matched_q95=float(np.quantile(match_scores,.95)),
            random_q95=float(np.quantile(random_scores,.95)),random_wins=int(np.sum(avg>random_scores)),by_frame=by_frame)
    s=stats['32'];fr=list(s['by_frame'].values())
    subsets={}
    for label,condition in [('strict',lambda e:e['strict_match']),('all_exact',lambda e:e['all_exact']),('changed',lambda e:e['changes']),
           ('same',lambda e:not e['changes']),('one_or_more_wrong',lambda e:not all(e['correct']))]:
        keep=np.array([condition(parents[e['id']]) for e in rows])
        fs=sorted(set(names[keep]));v=np.mean([gain[keep & (names==f)].mean(0) for f in fs],axis=0)
        subsets[label]=dict(n=int(keep.sum()),families=len(fs),top=float(v[s['units']].sum()),total=float(v.sum()))
    result=dict(budgets=stats,net=total,positive=pos,negative=neg,positive_units=int(np.sum(mean>0)),negative_units=int(np.sum(mean<0)),
        full_lower=lower(all_f,.0125),rmse_gap=float(np.mean(np.sqrt(peer_mse)-np.sqrt(own_mse))),subsets=subsets,
        concentration=bool(s['majority_lower']>0 and lower(all_f,.0125)>0 and all(x['total']>0 and x['top']>0 for x in fr)),
        remainder=bool(s['rest_lower']>0 and all(x['rest']>0 for x in fr)),
        beyond_variance=bool(s['nearest_count']==32 and s['matched_min']==32 and s['variance_lower']>0 and s['nearest_lower']>0 and
            s['top']>max(s['matched_q95'],s['random_q95']) and all(x['top']>x['variance'] and x['matched_gain']>0 for x in fr)))
    return result,dict(mean=mean,by_family=by,families=np.array(families),by_frame=np.stack([gain[frames==w].mean(0) for w in range(2,6)]))
