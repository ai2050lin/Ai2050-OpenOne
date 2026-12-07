"""Independent direct-lens fits and all 96 site comparison scores from archived predictions."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
import plant_fruit_name_answer_site as check

def verify():
    folder=Path(check.read(check.study.OUT/'run-location.json')['record'])
    src=Path(check.read(folder/'review.json')['scratch'])
    qs=check.lines(src/'questions.jsonl')
    qsidx={q['case_id']:i for i,q in enumerate(qs)}
    fit=[i for i,q in enumerate(qs) if q['cohort']=='fit' and q['frame']==0 and q['mode']=='common']
    rows=check.lines(check.OUT/'case_results.jsonl')
    idx=[qsidx[r['case_id']] for r in rows]
    y=np.array([r['scores'] for r in check.lines(src/'case_results.jsonl')])
    y-=y.mean(1,keepdims=True)
    assert np.array_equal(y[idx],np.array([r['actual'] for r in rows]))
    with np.load(src/'site-colour-readouts.npz',allow_pickle=False) as d:
        x=d['scores']
    mu=y[fit].mean(0)
    err=0.
    for b in check.study.scoring.BLOCKS:
        for site,pos in [('name',1),('answer',2)]:
            tr=x[fit,b+1,pos]
            slope=np.linalg.lstsq((tr-tr.mean(0)).reshape(-1,1),(y[fit]-mu).ravel(),rcond=None)[0][0]
            pred=mu+slope*(x[idx,b+1,pos]-tr.mean(0))
            err=max(err,float(np.max(np.abs(pred-[r['predictions'][f'direct/{b}/{site}'] for r in rows]))))
    results=check.read(check.OUT/'conclusion.json')
    nchecks=0
    for label,panels in results['metrics'].items():
        method,b=label.split('/B')
        for panel,cs in panels.items():
            group=[r for r in rows if r['mode']+'-'+str(r['frame'])==panel]
            def errors(name):
                return np.array([np.mean(abs(np.array(r['predictions'][name])-r['actual'])) for r in group])
            cur=errors(f'{method}/{b}/answer')
            for comp,c in cs.items():
                base=errors(f'{method}/{b}/name' if comp=='name' else comp)
                n=int((cur!=base).sum())
                p=min(1.,96*binomtest(int((cur<base).sum()),n,.5,alternative='greater').pvalue) if n else 1.
                assert c['passed']==bool(cur.mean()<=.9*base.mean() and p<=.05)
                assert abs(c['mae']-cur.mean())<1e-12 and p==c['adjusted_p']
                nchecks+=1
    assert err<1e-10 and nchecks==96
    out=dict(verified_direct_vectors=8*len(rows),max_direct_error=err,checked_site_comparisons=nchecks)
    check.save(check.OUT/'verification.json',out)
    print(out)

if __name__=='__main__':
    verify()
