"""Independent projection, dual-kernel forecast, and matched-pair audit for the private fruit study."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gpt5'))
from plant_fruit_name_signal import OUT,read,save,lines,parent,scoring,MDL


def verify():
    rec=Path(read(OUT/'run-location.json')['record'])
    work=Path(read(rec/'review.json')['scratch'])
    qs=lines(rec/'questions.jsonl')
    records=lines(work/'name-predictions.jsonl')
    results=lines(work/'case_results.jsonl')
    report=read(work/'conclusion.json')
    assert [q['case_id'] for q in qs]==[r['id'] for r in records]==[r['case_id'] for r in results]
    tr=[i for i,q in enumerate(qs) if q['cohort']=='fit' and q['mode']=='common' and q['frame']==0]
    held=np.array([i for i,q in enumerate(qs) if q['cohort']=='held'])
    assert len(set(qs[i]['family_id'] for i in tr)&{qs[i]['family_id'] for i in held})==0
    choices=read(rec/'protocol.json')['analysis']['selection']['choices']
    ids=sorted(set().union(*map(set,choices)))
    pos=[[ids.index(t) for t in group] for group in choices]
    norm=parent.layers.local.matrix('model.norm.weight')
    head=parent.layers.local.matrix('lm_head.weight',ids)
    eps=read(MDL/'config.json')['rms_norm_eps']
    vectors=[]
    err=0.
    browser_case=None
    with np.load(work/'site-colour-readouts.npz',allow_pickle=False) as recon:
        s=recon['scores']
    for path in sorted(work.glob('fields-*.npz')):
        with np.load(path,allow_pickle=False) as f:
            bits=f['hs']
            for k,case in enumerate(f['case_ids'].tolist()):
                i=len(vectors)
                assert case==records[i]['id'] and f['sites'][k].tolist()==qs[i]['sites']
                x=(bits[k].astype('uint32')<<16).view('float32').astype('d')
                logits=((x/np.sqrt(np.einsum('abc,abc->ab',x,x)[:,:,None]/5120+eps))*norm)@head.T
                out=np.stack([logsumexp(logits[...,g],axis=-1) for g in pos],axis=-1)
                err=max(err,float(np.abs(out-out.mean(-1,keepdims=True)-s[i]).max()))
                vectors.append(x[[b+1 for b in scoring.BLOCKS],1].copy())
                if qs[i]['cohort']=='held' and browser_case is None:
                    browser_case=dict(id=case,row=i,shard=path.name,dimension=71,block=24,values=x[25,:,71].tolist())
    raw=np.array([r['scores'] for r in results])
    native=raw-raw.mean(1,keepdims=True)
    labels=np.array([[c in q['answers'] for c in scoring.COLORS] for q in qs],dtype='d')
    y=np.column_stack((native,labels))
    fit_y=y[tr].mean(0)
    def gram(mat):
        x=np.asarray(mat,dtype='d')
        x=x-x[tr].mean(0)
        g=x@x[tr].T
        trace=np.trace(g[tr])/len(tr)
        return g/trace if trace>1e-14 else np.zeros_like(g)
    def indicators(sets):
        # Build by membership with a different vocabulary order from the worker.
        keys=list(dict.fromkeys(k for entry in sets for k in sorted(entry)))
        return np.array([[k in entry for k in keys] for entry in sets],dtype='d')
    words=[[q['input_ids'][j] for j in q['span']] for q in qs]
    toks=sorted({v for w in words for v in w})
    tbl=dict(zip(toks,parent.layers.local.matrix('model.embed_tokens.weight',toks)))
    names=[' '+q['display'].lower()+' ' for q in qs]
    core=sum(map(gram,[indicators([{q['botanical_family']} for q in qs]),
        indicators([set(zip(n,n[1:],n[2:])) for n in names]),
        [[len(w),len(q['display']),len(q['display'].split()),q['span'][0]] for q,w in zip(qs,words)],
        [np.stack([tbl[v] for v in w]).mean(0) for w in words],[tbl[w[-1]] for w in words]]))/5
    kernels={'static':core}
    for j,b in enumerate(scoring.BLOCKS):
        kernels['B'+str(b)]=.5*(core+gram([v[j] for v in vectors]))
    forecast={'prior':np.tile(fit_y,(len(qs),1))}
    max_pred=0.
    for name,k in kernels.items():
        coef=np.linalg.lstsq(k[tr]+.5*np.eye(len(tr)),y[tr]-fit_y,rcond=None)[0]
        forecast[name]=fit_y+k@coef
        forecast[name][:,11:]=np.clip(forecast[name][:,11:],0,1)
    for m,v in forecast.items():
        logged=np.array([records[i]['pred'][m]['native']+records[i]['pred'][m]['reference'] for i in held])
        max_pred=max(max_pred,float(np.abs(v[held]-logged).max()))
    passed=Counter()
    for panel,blocks in report['metrics'].items():
        mode,frame=panel.split('-')
        ix=[i for i in held if qs[i]['mode']==mode and qs[i]['frame']==int(frame)]
        for block,tar in blocks.items():
            for t,comp in tar.items():
                def loss(k):
                    f=forecast[k]
                    return abs(f[ix,:11]-native[ix]).mean(1) if t=='native' else ((f[ix,11:]-labels[ix])**2).mean(1)
                cur=loss(block)
                for ctl,cell in comp.items():
                    base=loss(ctl)
                    n=int((cur!=base).sum())
                    p=min(1.,64*binomtest(int((cur<base).sum()),n,.5,alternative='greater').pvalue) if n else 1.
                    ok=cur.mean()<=.90*base.mean() and p<=.05
                    assert abs(cell['adjusted_p']-p)<1e-12 and abs(cell['error']-cur.mean())<1e-10 and cell['passed']==ok
                    passed[t]+=int(ok)
    by={r['id']:r for r in records}
    matched=0
    for group in read(work/'same-red.json').values():
        for method in ('same_red','late_recovery'):
            pairs=group[method]['pairs']
            assert len({p[k] for p in pairs for k in ('right','wrong')})==len(pairs)*2
            for p in pairs:
                a,b=[by[p[k]] for k in ('right','wrong')]
                assert a['correct'] and not b['correct'] and a['output']==b['output']=='red'
                assert [a[k] for k in ('frame','mode','family','name_tokens','name_words')]==[b[k] for k in ('frame','mode','family','name_tokens','name_words')]
                assert len(a['refs'])==len(b['refs'])
                if method=='late_recovery': assert a['b32_reference_margin']<0 and b['b32_reference_margin']<0
                matched+=1
    assert err<1e-10 and max_pred<1e-9
    out=dict(checked_native_readouts=s.size,checked_held_vectors=len(held)*6*2,checked_comparisons=64,
        max_readout_error=err,max_forecast_error=max_pred,passed_comparisons=dict(passed),strict_pair_entries_checked=matched,browser=browser_case)
    save(OUT/'verification.json',out)
    print(out,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        verify()
