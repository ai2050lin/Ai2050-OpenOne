"""Open held targets after verifying the forecast seal and compare matched family errors."""
import numpy as np
from early_fine_history import D,TARGET,NATIVE,read,save,file_sha
from unaided_colour_memory import lines,write_lines
from early_fine_predict import targets,BASELINES,FORMS

def evaluate():
    seal=read(D/'forecast-seal.json');assert seal['predictions']==file_sha(D/'forecasts.jsonl') and seal['training_parameters']==file_sha(D/'frozen-fits.json')
    sf=read(D/'frozen-fits.json');ids=seal['held'];n=len(ids);table=read(D/'material.json')['table']
    source={r['case_id']:r for r in lines(TARGET/'case_results.jsonl') if r['panel']=='request'}
    by={(r['id'],r['arm'],r['form']):r for r in lines(D/'forecasts.jsonl')}
    cats=np.array([source[table[k]['cases']['color']]['expected'] for k in ids]);hues=sorted(set(cats));rng=np.random.default_rng(3263)
    boot=rng.integers(n,size=(30000,n));perm=np.tile(np.arange(n),(3999,1))
    for h in hues:
        ix=np.flatnonzero(cats==h);perm[:,ix]=np.stack([rng.permutation(ix) for _ in range(3999)])
    panels={};margins={}
    for a in ('color','shape'):
        rs=[source[table[k]['cases'][a]] for k in ids]
        for f in FORMS:
            tag=a+'/'+f;y=targets(rs,f,sf['nuisance'][tag]);ps=[by[k,a,f]['predictions'] for k in ids]
            errors={m:np.array([np.mean((row[m]-yi)**2) for row,yi in zip(ps,y)]) for m in ps[0]}
            e=errors['base_state'];diff={}
            for b in BASELINES:
                eb=errors[b];gain=1-e.mean()/eb.mean()
                resampled=1-e[boot].mean(1)/eb[boot].mean(1)
                lo,hi=np.quantile(resampled,[.025/18,1-.025/18])
                diff[b]=dict(mse=float(eb.mean()),reduction=float(gain),lo=float(lo),hi=float(hi),wins=int(np.count_nonzero(e<eb)),passes=bool(gain>=.02 and lo>0))
            term=sf['permutation'][tag];base=np.array(term['base']);state=np.array(term['state'])
            assert np.allclose(base+state,[p['base_state'] for p in ps],atol=1e-12,rtol=0)
            null=np.mean((base[None]+state[perm]-y[None])**2,axis=(1,2))
            p=float((1+np.count_nonzero(null<=e.mean()+1e-15))/4000)
            panels[tag]=dict(mean_errors={m:float(v.mean()) for m,v in errors.items()},contrasts=diff,permuted_p=p,
                passes=all(v['passes'] for v in diff.values()) and p<=.025)
            for j,r in enumerate(rs):
                k=r['case_id'];margins.setdefault(k,{})[f]=dict(actual=y[j].tolist(),predicted=ps[j]['base_state'],baseline=ps[j]['base'],pred_early=ps[j]['state'],raw_scores=(np.logaddexp(r['scores']['lower'],r['scores']['title']).tolist() if f=='pooled' else r['scores'][f]),
                    mse={m:float(v[j]) for m,v in errors.items()},gain=float(errors['base'][j]-e[j]))
    out=[];original={q['case_id']:q for q in lines(NATIVE/'questions.jsonl')}
    for key,r in source.items():
        q=original[key];t=table[r['id']];assert r['input_ids']==q['input_ids']
        why=None if key in margins else ('原较长句式行为门未通过' if r['frame'] else '发现家族，用于拟合' if t['fit'] else '同基本色对照数未过原门')
        out.append(dict(case_id=key,id=r['id'],noun=r['noun'],family=t['family'],frame=r['frame'],arm=r['attribute'],prompt=q['prompt'],actual_input=r['actual_input'],input_ids=q['input_ids'],generated=r['generated_ids'],output=r['output'],eos=r['eos'],sites=q['sites'],span=q['span'],changed=q['changed_position'],metrics=margins.get(key),missing=why,shared_field=r['id'] if r['frame']==0 else None))
    write_lines(D/'case_results.jsonl',out)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],fit=len(seal['train']),held=n,hues={h:int(sum(cats==h)) for h in hues},
         panels=panels,pooled_pass=n>=24 and len(hues)>=3 and all(panels[a+'/pooled']['passes'] for a in ('color','shape')),frames_passed=[0],new_model_forwards=0))
    print('Paired family evaluation',n,'primary colour and shape',[(a,panels[a+'/pooled']['contrasts']['base'],panels[a+'/pooled']['permuted_p']) for a in ('color','shape')],flush=True)
