"""Independent decoding of the saved complete third-token distributions."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax,rel_entr
from colon_cache_cross import ARMS,D,PARENT,ROOT,read,rows,save,file_sha
from colon_cache_cross_metrics import panels
from b29_cache_review import PAGE

def audit(rr,cap,stage):
    groups=defaultdict(list);examples={};checked=0;pilotfull=0;maxerr=0
    for r in rr:
        if r.get('fields'):groups[r['fields']].append(r)
    parent=rows(PARENT/('pilot-cases.jsonl' if stage=='pilot' or not cap['pilot_pass'] else 'case_results.jsonl'))
    idx={r['case_id']:r for r in parent}
    pilot=rows(PARENT/'pilot-cases.jsonl');pilot_ix={r['case_id']:r['row'] for r in pilot}
    with np.load(PARENT/'pilot-third-vocab-000.npz') as f:prior={k:f[k] for k in f.files}
    for name,part in groups.items():
        with np.load(D/name) as f:ids,aa,ww,raw=(f[k] for k in ('ids','arms','words','data'))
        assert len(raw)==sum(len(r['cells']) for r in part)
        for r in part:
            cid=r['case_id'];old=idx[cid];assert r['prompt']==old['prompt'] and r['input_ids']==old['input_ids']
            tokens=r['ids'];cells={(c['cache'],c['word']):c for c in r['cells']}
            assert len(cells)==len(r['cells']) and tokens==[old['arms'][a]['ids'][0] for a in ARMS]
            base_at=cells['native',tokens[0]]['at'];base=raw[base_at]
            convert=lambda w:(np.multiply(w.astype(np.uint32),65536,dtype=np.uint32).view(np.float32)).astype(np.float64)
            prob=softmax(convert(base));pointers={}
            for (a,w),c in cells.items():
                j=c['at'];assert (ids[j],aa[j],ww[j])==(cid,a,w)
                words=raw[j]^base if j!=base_at else base
                v=convert(words);winner=int(np.argmax(v));top_logit=float(v[winner])
                v[winner]=-np.inf;second=int(np.argmax(v));runner=float(v[second]);v[winner]=top_logit
                assert c['top']==[winner,top_logit,second,runner]
                if w==tokens[ARMS.index(a)]:
                    assert (c['top']==old['arms'][a]['trace'][1])==r['checks']['old_diagonal'] or not r['checks']['old_diagonal']
                    if cid in pilot_ix:
                        k=pilot_ix[cid];same=np.array_equal(words,prior[a][k]) and np.array_equal(words,prior['live_'+a][k])
                        if r['checks']['pilot_full']:assert same
                        pilotfull+=int(same)
                kl=float(rel_entr(prob,softmax(v)).sum())
                if c['kl'] is not None:
                    err=abs(kl-c['kl']);maxerr=max(maxerr,err);assert err<=1e-10
                pointers[a+':'+str(w)]=[float(v[0]),float(v[1532]),float(v[-1])]
                checked+=1
            if r['eligible']:
                assert len(cells)==3*len(set(tokens))
                for a in ARMS[1:]:
                    w=tokens[ARMS.index(a)];c,v,t=[cells[s]['kl'] for s in [(a,tokens[0]),('native',w),(a,w)]]
                    eff=r['effects'][a];assert [eff[k] for k in ('C','W','T','I')]==[c,v,t,t-c-v]
            examples[cid]=dict(base=base_at,vocab=len(base),coordinates=pointers)
    return dict(cells=checked,full_pilot_diagonals=pilotfull,max_kl_error=maxerr),examples

def result():
    full=rows(D/'case_results.jsonl');cap=read(D/'capture.json');pilot=rows(D/'pilot-cases.jsonl')
    assert [r['case_id'] for r in full]==[r['case_id'] for r in rows(D/'questions.jsonl')]
    au,example=audit(full,cap,'main');pa,_=audit(pilot,cap,'pilot')
    p=panels(full) if cap['pilot_pass'] else {s:dict(n=sum(r['split']==s for r in full),valid=0,material=False) for s in ('discovery','holdout')}
    gates={}
    for k in ('E','V','I'):
        ok=all(s['material'] and s['summary'][k]['ci'][0]>.01 for s in p.values())
        if k=='E':ok=ok and all(s['summary'][k]['median']>0 and s['summary'][k]['positive']*2>s['valid'] for s in p.values())
        neg=k=='I' and all(s['material'] and s['summary'][k]['ci'][1]<-.01 for s in p.values())
        gates[k]='positive' if ok else ('negative' if neg else 'unresolved')
    con=dict(run=cap['run'],planned=len(full),measured=cap['measured'],cells=au['cells'],pilot=cap['pilot_pass'],panels=p,gates=gates)
    chosen={}
    for split in p:
        valid=[r for r in full if r['split']==split and r.get('eligible') and cap['pilot_pass']]
        if valid:
            for r in (min(valid,key=lambda x:x['effects']['E']),max(valid,key=lambda x:x['effects']['E'])):chosen[r['case_id']]=r
    for r in full:
        if r['noun'] in ('nose','muzzle') and r.get('fields'):chosen[r['case_id']]=r
    if not chosen:chosen={r['case_id']:r for r in full if r.get('fields')}
    save(D/'conclusion.json',con);save(D/'validation.json',dict(main=au,pilot=pa))
    save(D/'view-check.json',dict(page=PAGE,samples=[dict(id=k,**example[k]) for k in chosen],
         missing=next((r['case_id'] for r in full if not r.get('fields')),None)))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=bool(r.get('fields'))) for r in full])
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js'
    db=dict(rows=full,hashes={n:file_sha(D/n) for n in cap['files']},vocab=next(iter(example.values()))['vocab'])
    view=Path(__file__).with_name('colon_cache_cross_view.html').read_text('utf8')
    view=view.replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',(libs/'fflate/umd/index.js').read_text('utf8'))
    view=view.replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    for lic in (plot.with_suffix('.js.LICENSE.txt'),libs/'fflate/LICENSE'):view+='<template>'+lic.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(view,'utf8')
    print(json.dumps(con,ensure_ascii=False))
if __name__=='__main__':result()
