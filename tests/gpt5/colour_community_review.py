"""Independently rebuild family counts, marginal constraints and local diagnostics."""
from collections import Counter, defaultdict
from math import comb
import numpy as np
from colour_unit_community import OUT, lines, read, save


def review():
    cs=lines(OUT/'case_results.jsonl');c=read(OUT/'conclusion.json')
    by={r['case_id']:r for r in cs}
    assert len(by)==len(cs)==698 and len({tuple(r['input_ids']) for r in cs})==698
    total=0;peak=0.
    for split in ('discovery','holdout'):
        with np.load(OUT/f'{split}-fields.npz',allow_pickle=False) as z:
            A,Y,S=z['a'],z['y'],z['attr']
            for i,id_ in enumerate(z['ids'].tolist()):
                r=by[id_];arr=S[i]
                pos=np.argsort(-arr,kind='stable')[:8].tolist()
                assert pos==r['top_units'] and np.isfinite(arr).all() and r['split']==split
                assert r['position']==len(r['input_ids'])-1 and r['input_token']==r['input_ids'][-1]
                assert all(0<=k<=r['position'] for k in r['span'])
                assert np.isfinite((A[i].astype(np.uint32)<<16).view(np.float32)).all()
                assert np.isfinite((Y[i].astype(np.uint32)<<16).view(np.float32)).all()
                total+=len(arr)
        checks=read(OUT/f'{split}-derivative-check.json')
        peak=max(peak,max(abs(t['analytic']-t['independent']) for t in checks))
    panel=[r for r in cs if r['held_panel']]
    assert len(panel)==len({(r['domain'],r['family']) for r in panel})==c['held_families']
    grouped=defaultdict(list)
    for r in panel:
        grouped[r['domain'],r['top_id']].append(set(r['top_units']))
    diagnostic=[]
    for edge in c['outcomes']:
        a,b=edge['pair']
        prob=np.array([1.]);expected=lower=upper=observed=0
        for rs in grouped.values():
            n=len(rs);ka=sum(a in x for x in rs);kb=sum(b in x for x in rs)
            lo=max(0,ka+kb-n);hi=min(ka,kb)
            dist=np.zeros(hi+1)
            for j in range(lo,hi+1):
                dist[j]=comb(ka,j)*comb(n-ka,kb-j)/comb(n,kb)
            prob=np.convolve(prob,dist)
            expected+=ka*kb/n;lower+=lo;upper+=hi;observed+=sum(a in x and b in x for x in rs)
        assert abs(expected-edge['expected'])<1e-10 and observed==edge['observed']
        diagnostic.append(dict(pair=[a,b],lower=lower,upper=upper,observed=observed,identifiable=upper>lower,
                        conditional_two_column_tail=float(prob[observed:].sum())))
    pairs=defaultdict(dict)
    for r in cs:
        if r['split']=='holdout' and r['domain']=='object' and r['frame']==1 and r['native_valid']:
            pairs[r['family']][r['assignment']]=r
    tri=[x for x in pairs.values() if set(x)=={'name','AB','BA'} and x['name']['colour'] and not x['AB']['colour'] and not x['BA']['colour']]
    noncolour=[r for r in cs if r['assignment']=='name' and not r['colour']]
    exclusions=[r for r in cs if not r['native_valid']]
    save(OUT/'validation.json',dict(cases=len(cs),unique_inputs=698,values=total,finite_diff_cases=6,derivative_max=peak,
         actual_id_mismatch=sum(r['top_id']!=r['top_replay'] for r in cs),
         wrong_pool=sum(r['pool_error']>.0001 for r in cs),largest_pool_error=max(r['pool_error'] for r in cs),
         excluded_by_source=dict(Counter(r['source'] for r in exclusions)),
         natural_noncolour=dict(Counter(r['source']+'/'+r['first'] for r in noncolour)),
         held_codes=dict(Counter(x[k]['first'] for x in tri for k in ('AB','BA'))),code_sets=len(tri),
         stratum_bounds=diagnostic,variable_edges=sum(e['identifiable'] for e in diagnostic),
         direct_cases=sum(r['assignment']=='name' for r in cs),native_top_ties=sum(r['ties']>1 and r['native_valid'] for r in cs)))
    print('Independently checked',total,'signed values and',len(panel),'separate families.',flush=True)


if __name__=='__main__':
    review()
