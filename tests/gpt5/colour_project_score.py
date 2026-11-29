"""Summarize 5120-dimensional real writes separately from unit and diagonal energies."""
import numpy as np

def summarize(rows,arms,controls,metadata):
    fam=np.array([r['family'] for r in rows]);frames=np.array([r['frame'] for r in rows])
    families=sorted(set(fam))
    def by_family(x):return np.array([x[fam==f].mean() for f in families])
    bs=np.random.default_rng(3237).integers(len(families),size=(10000,len(families)))
    def interval(x,q):
        means=by_family(x)[bs].mean(1)
        return [float(t) for t in np.quantile(means,q)]
    def frame_mean(x):return [float(x[frames==w].mean()) for w in range(2,6)]
    p,o,z=(arms[k] for k in ('peer','own','zero'))
    gains={k:p[k]-o[k] for k in ('units','diagonal','total','top','rest','cross')}
    gains['symmetric']=gains['top']+.5*gains['cross']
    tables={}
    for metric,width in [('units',17408),('diagonal',5120),('total',5120)]:
        rms={n:np.sqrt(arms[n][metric]/width) for n in ('own','peer','zero')}
        tables[metric]=dict(energies={n:float(arms[n][metric].mean()) for n in arms},
            rmse={n:float(x.mean()) for n,x in rms.items()},relative_energy=float(gains[metric].mean()/p[metric].mean()),
            net=float(gains[metric].mean()))
    rms=np.sqrt(o['total']/5120);tests={}
    for n,base in [('peer',p),('zero',z)]:
        ref=np.sqrt(base['total']/5120);diff=ref-rms
        red=float(diff.mean()/ref.mean());lo=interval(diff,[.0125])[0];fw=frame_mean(diff)
        tests[n]=dict(reduction=red,lower=lo,difference=float(diff.mean()),frames=fw,passed=bool(red>=.05 and lo>0 and min(fw)>0))
    energies={n:{k:float(arms[n][k].mean()) for k in ('top','rest','cross','total')} for n in ('own','peer')}
    cross=gains['cross'];ci=interval(cross,[.0125,.9875]);fw=frame_mean(cross)
    half=gains['symmetric']-.5*gains['total'];lo=interval(half,[.025])[0]
    gain_summary={k:dict(mean=float(g.mean()),frames=frame_mean(g),positive_edges=int((g>0).sum()),
                           positive_families=int((by_family(g)>0).sum())) for k,g in gains.items()}
    remainder_lower=interval(gains['rest'],[.025])[0]
    random=np.stack(controls['random']);sel=gains['symmetric'];var=controls['variance']
    extra=dict(random_mean=float(random.mean()),random_q95=float(np.quantile(random.mean(1),.95)),random_wins=int(np.sum(random.mean(1)<sel.mean())),
        variance=float(var.mean()),top_minus_variance=float(np.mean(sel-var)),lower=interval(sel-var,[.025])[0],frames=frame_mean(sel-var))
    for n,tag in [('own',o),('peer',p)]:
        extra[n+'_cross_positive']=int((tag['cross']>0).sum())
    strata={}
    for key,fn in [('strict',lambda e:e['strict_match']),('all_exact',lambda e:e['all_exact']),('change',lambda e:e['changes']),
        ('any_wrong',lambda e:not all(e['correct'])),('same',lambda e:not e['changes'])]:
        mask=np.array([fn(metadata[r['id']]) for r in rows]);fs=sorted(set(fam[mask]))
        groupmean=lambda x:float(np.mean([x[(fam==f)&mask].mean() for f in fs]))
        strata[key]=dict(n=int(mask.sum()),families=len(fs),net=groupmean(gains['total']),cross=groupmean(cross),symmetric=groupmean(sel))
    res=dict(tables=tables,tests=tests,energies=energies,gain=gain_summary,subgroups=strata,controls=extra,
        share=float(sel.mean()/gains['total'].mean()) if gains['total'].mean()>0 else None,
        cross_ci=ci,cross_direction=('positive' if ci[0]>0 and min(fw)>0 else 'negative' if ci[1]<0 and max(fw)<0 else 'unresolved'),
        majority_lower=lo,majority=bool(lo>0 and min(frame_mean(gains['total']))>0),remainder_lower=remainder_lower,
        remainder=bool(remainder_lower>0 and min(frame_mean(gains['rest']))>0),primary=all(m['passed'] for m in tests.values()))
    return res,gains
