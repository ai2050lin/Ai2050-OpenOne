"""Independent ridge check, signed raw values and portable same-genus replay."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from colour_community_fields import bits
from colour_factor_view import pack
from epithet_early_pair import OUT,lines,read,save

PAGE='物品原值-3D.html'

def audit(q,pairs,ids,E0,E8,A,forecast,pred_ids):
    qmap={r['case_id']:r for r in q}
    lookup={k:i for i,k in enumerate(ids)}; mapping={k:i for i,k in enumerate(pred_ids)}
    train=[r for r in pairs if r['stage']=='discovery'];held=[r for r in pairs if r['stage']=='confirm']
    def delta(raw,edges):
        return np.array([raw[lookup[e['ids'][1]]].astype('f8')-raw[lookup[e['ids'][0]]].astype('f8') for e in edges])
    y=delta(bits(A),train);actual=delta(bits(A),held)
    diffs={}
    for method,matrix in [('b8',E8),('static_last',E0)]:
        features=bits(matrix);x=delta(features,train);test=delta(features,held)
        u,s,vt=np.linalg.svd(x,full_matrices=False)
        penalty=.05*np.sum(x*x)
        prediction=((test@vt.T)*(s/(s*s+penalty)))@(u.T@y)
        diffs[method]=float(np.max(np.abs(prediction-forecast[method])))
    assert max(diffs.values())<2e-5
    max_error=0.;names={}
    for i,r in enumerate(held):
        assert i==mapping[r['id']]
        idx=[lookup[v] for v in r['ids']]
        ur=[qmap[v] for v in r['ids']]
        assert len({v['genus'] for v in ur})==1 and all(v['stage']=='confirm' for v in ur)
        assert all(v['first_token_id']==v['generated_ids'][0] for v in ur)
        peer=held[mapping[r['peer']]]
        assert peer['epithets']==r['epithets'] and peer['genus']!=r['genus']
        for m,c in r['scores'].items():
            f=forecast.get(m)
            g=f[i] if f is not None else (forecast['b8'][mapping[r['peer']]] if m=='other_genus' else
                 (-forecast['b8'][i] if m=='misassigned' else np.zeros_like(actual[i])))
            err=(actual[i]-g);rmse=float(np.linalg.norm(err)/np.sqrt(17408))
            assert int(np.argmax(abs(err)))==c['worst']
            max_error=max(max_error,abs(rmse-c['rmse']))
        for v in ur:names[v['case_id']]=v['noun']
    assert max_error<1e-10 and len(names)==192
    strict=set()
    for r in pairs:
        if r['stage']=='confirm' and all(r['correct']) and r['references'][0]!=r['references'][1] and all(v=='corroborated' for v in r['grades']):strict.add(r['family'])
    assert len(strict)==read(OUT/'conclusion.json')['strict_reference_families']
    save(OUT/'validation.json',dict(cases=len(ids),fit_pairs=len(train),held_pairs=len(held),held_families=len({r['family'] for r in held}),
             independent_svd_max=diffs,all_method_rmse_max=max_error,strict_reference_families=len(strict)))

def render():
    q=lines(OUT/'case_results.jsonl');pairs=lines(OUT/'pairs.jsonl')
    with np.load(OUT/'native.npz') as n,np.load(OUT/'predictions.npz') as f:
        ids=n['ids'].tolist();E0=n['e0'];E8=n['e8'];A=n['a'];pred_ids=f['ids'].tolist()
        pred={k:f[k] for k in ('b8','static_last','pooled','char')}
    with threadpool_limits(limits=4):audit(q,pairs,ids,E0,E8,A,pred,pred_ids)
    native={k:pack(E8[i].astype('<u2').tobytes()+A[i].astype('<u2').tobytes()) for i,k in enumerate(ids)}
    predicted={k:pack(np.stack([pred['b8'][i],pred['pooled'][i]]).astype('<f4').tobytes()) for i,k in enumerate(pred_ids)}
    qmap={v['case_id']:v for v in q};imap={k:i for i,k in enumerate(ids)};pmap={k:i for i,k in enumerate(pred_ids)}
    records=[]
    for p in pairs:
        ends=[qmap[k] for k in p['ids']]
        records.append(dict(id=p['id'],stage=p['stage'],ids=p['ids'],names=p['names'],peer=p.get('peer'),frame=p['frame'],
            cases=[{k:r[k] for k in ('case_id','noun','prompt','input_ids','reads','g_positions','e_positions','output','expected','grade','first_token_id')} for r in ends]))
    held=[e for e in pairs if e['stage']=='confirm']
    worst=max(held,key=lambda e:abs(e['scores']['b8']['worst_true']-e['scores']['b8']['worst_pred']))
    other=min(held,key=lambda e:e['scores']['b8']['cosine'])
    train=next(e for e in pairs if e['stage']=='discovery')
    probes=[]
    for r in (worst,other,train):
        i,j=[imap[k] for k in r['ids']]
        u=r.get('scores',{}).get('b8',{}).get('worst',17);k=427
        t=r['id'];actual=bits(A[[i,j],u]);z=bits(E8[[i,j],k])
        forecasts=([float(pred['b8'][pmap[t],u]),float(pred['pooled'][pmap[t],u]),float(pred['b8'][pmap[r['peer']],u]),0.] if t in pmap else None)
        probes.append(dict(id=t,lookup=r['names'][0],unit=u,a=actual.tolist(),delta=float(actual[1]-actual[0]),coord=k,e=z.tolist(),
            forecasts=forecasts,words=r['answers'],first_ids=r['first_ids'],positions=[qmap[c]['reads'] for c in r['ids']],
            tokens=[[qmap[c]['input_ids'][loc] for loc in qmap[c]['reads']] for c in r['ids']]))
    encode=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('epithet_pair_view.html').read_text('utf8')
    base=Path(__file__).with_name('colour_factor_view.html').read_text('utf8')
    css=base[base.index('<style>')+7:base.index('</style>')]
    (OUT/PAGE).write_text(template.replace('/*STYLE*/',css).replace('/*ROWS*/',encode(records)).replace('/*NATIVE*/',encode(native)).replace('/*FORECAST*/',encode(predicted)),encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[],measured=True) for r in q])
    save(OUT/'view-check.json',dict(cases=len(q),pairs=len(pairs),probes=probes))
    print('Verified',len(q),'questions and',len(held),'held predictions.',flush=True)

if __name__=='__main__':render()
