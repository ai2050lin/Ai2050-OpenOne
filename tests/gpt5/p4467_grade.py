"""Join a committed forecast with local BF16 measurements; no model calls."""
import json
from scipy.stats import rankdata
from p4467_shared import np,read,need,src,BASE,file_sha
import p4467_forecast as fc
def evaluate(D,actual):
    checks=read(fc.D/'index.json')
    need(checks['state']=='completed' and checks['files']==src.inventory(fc.D),'forecast status')
    data={}
    for line in (fc.D/'case_results.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        data.setdefault(row['index'],{}).setdefault(row['label'],{})[row['symbol']]=row
    families=[]
    import p4466_run as b
    old=b.data()[0]['cases']
    scores={};table=[]
    for ep,entries in data.items():
        families.append(old[ep]['family'])
        v=[x for x in actual if x['stage']=='main' and x['mode']=='aliases' and x['ep']==ep]
        need(len(v)==56,'measurements')
        truth=np.array([r['peak'] for r in v])
        bad=np.array([r['over'] for r in v])
        best=truth==truth.max()
        for name in ['genus','family','lex',*entries]:
            if name in entries:
                pool=[entries[name][r['symbol']] for r in v]
                estimates=np.array([r['estimate'] for r in pool])
                ranks=np.array([r['rank'] for r in pool])
            else:
                ranks=np.array([r[name+'_main'] for r in v]);estimates=-ranks
            need(sorted(ranks)==list(range(1,57)),'order')
            hit=int(ranks[best].max())<=7
            corr=float(np.corrcoef(rankdata(truth),rankdata(estimates))[0,1]) if len(np.unique(estimates))>1 else 0.
            results=dict(index=ep,label=name,hit=bool(hit),worst=int(ranks[best].max()),spearman=corr,
                above=int(bad.sum()),missed=int((bad&(ranks>7)).sum()),
                peak_error=float(abs(truth.max()-estimates.max())) if name.endswith('ridge') else None)
            table.append(results)
            scores.setdefault(name,[]).append(results)
    groups=[]
    for name,v in scores.items():
        groups.append(dict(label=name,hits=sum(x['hit'] for x in v),count=len(v),missed=sum(x['missed'] for x in v),
            above=sum(x['above'] for x in v),median_rank=float(np.median([x['worst'] for x in v])),
            median_rho=float(np.median([x['spearman'] for x in v])),
            median_peak_error=float(np.median([x['peak_error'] for x in v])) if name.endswith('ridge') else None))
    src.write_csv(D/'forecast_scores.csv',table)
    src.write_csv(D/'forecast_summary.csv',groups)
    primary='hs33_final_ridge'
    bases=['genus','family','lex','embedding_cos','embedding_ridge','hs33_final_cos']
    names=[primary]+bases
    group,idx=np.unique(families,return_inverse=True)
    res=np.random.default_rng(4467).integers(0,len(group),(4000,len(group)))
    H=np.array([[int(x['hit']) for x in scores[n]] for n in names])
    acc=H.mean(1)
    draws=np.stack([np.bincount(idx,weights=x)[res].sum(1)/np.bincount(idx)[res].sum(1) for x in H])
    lo,hi=np.quantile(draws[0]-draws[1:].max(0),[.025,.975])
    delta=acc[0]-max(acc[1:])
    rho=next(x['median_rho'] for x in groups if x['label']==primary)
    return dict(primary=primary,baselines=bases,groups=groups,gain=float(delta),lower=float(lo),upper=float(hi),
          passed=bool(acc[0]>=.8 and delta>=.10 and lo>0 and rho>=.5),forecast=file_sha(fc.D/'index.json'))
