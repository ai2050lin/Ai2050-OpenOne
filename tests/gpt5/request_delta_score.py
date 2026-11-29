"""Score paired shifts against a common request offset, noun defaults and matched peers."""
from collections import Counter
import numpy as np
from request_delta_history import D,EARLY,TARGET,read,save,file_sha
from early_fine_predict import observed,FORMS
from request_delta_predict import CONTROLS,strata
from unaided_colour_memory import lines,write_lines

def raw(row,f):
    return np.logaddexp(row['scores']['lower'],row['scores']['title']) if f=='pooled' else np.array(row['scores'][f])

def score():
    seal=read(D/'forecast-seal.json');assert file_sha(D/'forecasts.jsonl')==seal['forecast'] and file_sha(D/'components.json')==seal['parts']
    data=read(D/'components.json');held=seal['held'];n=len(held);meta=read(D/'material.json')['table']
    parent={r['case_id']:r for r in lines(TARGET/'case_results.jsonl') if r['panel']=='request'}
    ps={(p['id'],p['form']):p for p in lines(D/'forecasts.jsonl')}
    rows={a:[parent[meta[k]['cases'][a]] for k in held] for a in ('color','shape')}
    groups=[strata(held,meta,v) for v in (False,True)]
    rng=np.random.default_rng(3264);T=3999;perms=[]
    for blocks in groups:
        order=np.tile(np.arange(n),(T,1))
        for group in blocks:
            if len(group)>1:order[:,group]=np.stack([rng.permutation(group) for _ in range(T)])
        perms.append(order)
    strict=np.array([i for i,k in enumerate(held) if k in data['donors']],dtype=int)
    boots={size:rng.integers(size,size=(30000,size)) for size in {n,len(strict)} if size}
    tables={};metrics={};M=len(CONTROLS)+1
    for f in FORMS:
        truth=observed(rows['color'],f)-observed(rows['shape'],f);mu=np.array(data['mean'][f]);pred=[ps[k,f]['predictions'] for k in held]
        e={k:np.array([np.mean(np.square(v[k]-y)) if k in v else np.nan for v,y in zip(pred,truth)]) for k in [*CONTROLS,'paired','delta','wrong']}
        check={}
        for m in (*CONTROLS,'wrong'):
            ix=strict if m=='wrong' else np.arange(n);nb=len(ix)
            if not nb:check[m]=dict(n=0,passes=False,reason='无同类同位错配家族');continue
            x=e['paired'][ix];y=e[m][ix];b=boots[nb];gain=1-x.mean()/y.mean()
            lo,hi=np.quantile(1-x[b].mean(1)/y[b].mean(1),[.025/M,1-.025/M])
            check[m]=dict(n=nb,original_mse=float(x.mean()),control_mse=float(y.mean()),gain=float(gain),lo=float(lo),hi=float(hi),wins=int(sum(x<y)),passes=bool(gain>=.02 and lo>0))
        comp=data['terms'][f];B=np.array(comp['base']);S=np.array(comp['delta'])
        assert np.allclose(B+S,[v['paired'] for v in pred],atol=1e-12,rtol=0)
        pvalues=[]
        for ix,order in enumerate(perms):
            included=strict if ix else np.arange(n)
            if not len(included):pvalues.append(1.);continue
            errs=np.square(B[included]+S[order[:,included]]-truth[included]).mean((1,2))
            pvalues.append(float((1+sum(errs<=e['paired'][included].mean()+1e-15))/(T+1)))
        raw_delta=np.stack([raw(a,f)-raw(b,f) for a,b in zip(rows['color'],rows['shape'])])
        avail=sum(len(g)>1 for g in groups[1])
        tables[f]=dict(controls=check,held=n,matched=len(strict),strict_nontrivial_strata=avail,permutation_p=pvalues,
            mean_shift=mu.tolist(),held_mean_shift=truth.mean(0).tolist(),observed_raw_word_shift=raw_delta.mean(0).tolist(),avg_unadjusted=float(raw_delta.mean()),
            zero_mse=float(np.mean(truth**2)),offset_mse=float(e['offset'].mean()),paired_mse=float(e['paired'].mean()),delta_only_mse=float(e['delta'].mean()),
            passes=bool(n>=24 and len(strict)>=24 and avail>=3 and all(c['passes'] for c in check.values()) and max(pvalues)<=.025))
        for j,k in enumerate(held):
            metrics.setdefault(k,{})[f]=dict(raw_color=raw(rows['color'][j],f).tolist(),raw_shape=raw(rows['shape'][j],f).tolist(),actual=truth[j].tolist(),
                subject_specific=(truth[j]-mu).tolist(),predicted=pred[j]['paired'],offset=mu.tolist(),baseline=pred[j]['base'],wrong=pred[j].get('wrong'),
                mse={m:float(arr[j]) if np.isfinite(arr[j]) else None for m,arr in e.items()})
    out=[]
    for r in lines(EARLY/'case_results.jsonl'):
        k=r['id'];direct=r['frame']==0;t=meta[k];peer=t['cases']['shape' if r['arm']=='color' else 'color'] if direct else None
        item={q:r[q] for q in ('case_id','id','noun','family','arm','frame','prompt','output','input_ids','generated','eos','sites','span','changed')}
        why=r['missing'] if not direct or k not in metrics else None
        item.update(metrics=metrics.get(k) if direct else None,missing=why,shared_field=k if direct else None,other_case=peer,wrong_identity=data['donors'].get(k) if direct else None)
        out.append(item)
    write_lines(D/'case_results.jsonl',out)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],forms=tables,passed=tables['pooled']['passes'],comparison_count=M,position_strata=[len(g) for g in groups[0]],strict_strata=[len(g) for g in groups[1]],fit=len(seal['fit']),legacy_failed_frame=1,model_runs=0))
    print('Paired evaluation',n,'strict:',len(strict),'gates',tables['pooled']['passes'],'p=',tables['pooled']['permutation_p'],flush=True)
