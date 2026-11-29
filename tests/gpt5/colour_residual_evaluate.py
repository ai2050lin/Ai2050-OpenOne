"""Report support, paired raw-unit errors and family-level uncertainty."""
from collections import Counter
import numpy as np
from epithet_repeat_score import group

def family_values(rows,metric):
    families=sorted({e['family'] for e in rows})
    return np.array([np.mean([metric(e) for e in rows if e['family']==f]) for f in families])

def contrast(rows,left,right,alpha):
    if not rows:return None
    a=family_values(rows,left);b=family_values(rows,right);d=b-a
    idx=np.random.default_rng(3235).integers(len(d),size=(10000,len(d)))
    return dict(own=float(a.mean()),base=float(b.mean()),delta=float(d.mean()),
        reduction=float(d.mean()/b.mean()) if b.mean()>0 else None,lower=float(np.quantile(d[idx].mean(1),alpha)))

def evaluate(rows,meta,cases,parent):
    parts={'all':rows,'all_exact':[e for e in rows if e['all_exact']],'any_fallback':[e for e in rows if not e['all_exact']],
       'strict_match':[e for e in rows if e['strict_match']],'changing_words':[e for e in rows if e['changes']],
       'stable_word':[e for e in rows if not e['changes']],'correct':[e for e in rows if all(e['correct'])],
       'either_wrong':[e for e in rows if not all(e['correct'])]}
    for w in range(2,6):parts['F'+str(w+1)]=[e for e in rows if e['frame']==w]
    groups={k:group(part) for k,part in parts.items()}
    read=lambda name:lambda r:r['scores'][name]['rmse']
    def pseudomean(e):return float(np.mean([p['mean_only'] for p in e['pseudo'].values()]))
    comps={n:contrast(rows,read('own'),read(n),.0125) for n in ('peer','zero')}
    comps['mean_vs_zero']=contrast(rows,read('mean_only'),lambda e:e['frame_scores']['mean_only']['rmse'],.0125)
    comps['mean_vs_shuffle']=contrast(rows,read('mean_only'),pseudomean,.0125)
    residual_gate=all(comps[n]['reduction']>=.05 and comps[n]['lower']>0 for n in ('peer','zero'))
    for w in range(2,6):
        g=groups['F'+str(w+1)];m=g['methods']
        residual_gate=residual_gate and g['families']>=20 and all(m['own']['rmse']<m[n]['rmse'] for n in ('peer','zero'))
    typical_gate=all(comps[n]['reduction']>=.05 and comps[n]['lower']>0 for n in ('mean_vs_zero','mean_vs_shuffle'))
    cap=groups['all_exact'];exact=contrast(parts['all_exact'],read('own'),read('peer'),.05)
    exact_gate=bool(exact and cap['families']>=12 and cap['n']>=24 and len(cap['frames'])>=3 and exact['reduction']>=.05 and exact['lower']>0)
    raw=family_values(rows,lambda e:e['raw_parent_gap']);adj=family_values(rows,lambda e:read('peer')(e)-read('own')(e))
    boot=np.random.default_rng(3235).integers(len(raw),size=(10000,len(raw)))
    bn=adj[boot].mean(1);bd=raw[boot].mean(1);positive=bd>0
    ci=[float(x) for x in np.quantile(bn[positive]/bd[positive],[.025,.975])]
    assert abs(raw.mean()-parent['comparisons']['peer_scaled']['mean'])<1e-10
    control={}
    for n in ['frame','word']:
        label=n+'_scores'
        control[n]={m:float(family_values(rows,lambda e:e[label][m]['rmse']).mean()) for m in ('own','peer','zero','mean_only','mean_transfer_own','mean_transfer_peer')}
    by_shuffle={}
    for n in rows[0]['pseudo']:
        by_shuffle[n]={k:float(family_values(rows,lambda e:e['pseudo'][n][k]).mean()) for k in ('own','peer','mean_only')}
    control['shuffle']={k:float(np.mean([v[k] for v in by_shuffle.values()])) for k in ('own','peer','mean_only')}
    shuffle_gaps=[v['peer']-v['own'] for v in by_shuffle.values()]
    support={stage:dict(Counter(m['level'] for q,m in zip(cases,meta) if q['stage']==stage)) for stage in ('discovery','confirm')}
    return dict(groups=groups,comparisons=comps,main_gate=bool(residual_gate),mean_gate=bool(typical_gate),all_exact_gate=exact_gate,
        exact_comparison=exact,controls=control,shuffle_results=by_shuffle,shuffle_gap_range=[float(min(shuffle_gaps)),float(max(shuffle_gaps))],
        support=support,gap=dict(parent=float(raw.mean()),conditional=float(adj.mean()),change=float((adj-raw).mean()),
          retained=float(adj.mean()/raw.mean()),ci=ci,positive_denominators=int(np.sum(positive))),
        strict_families=groups['strict_match']['families'],physical_families=parent['physical_families'])
