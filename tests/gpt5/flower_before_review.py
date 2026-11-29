"""Independent checks for fold identity, numerical values and the open replay."""
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from flower_before_write import OUT,FLOWER,ROOT,lines,read,save
from colour_community_fields import MODEL,bits
from colour_factor_view import pack

PAGE='物品原值-3D.html'

def verify():
    rows=lines(OUT/'case_results.jsonl')
    orig={r['case_id']:r for r in lines(FLOWER/'case_results.jsonl')}
    ids={r['case_id']:i for i,r in enumerate(rows)}
    plan=read(OUT/'protocol.json');fold=plan['analysis']['selection']['folds']
    model=read(MODEL/'model.safetensors.index.json')['weight_map']
    def weight(k):
        with safe_open(MODEL/model[k],framework='pt',device='cpu') as f:return f.get_tensor(k)
    W=weight('lm_head.weight')
    D=weight('model.layers.39.mlp.down_proj.weight')
    gamma=weight('model.norm.weight').double().numpy()
    eps=read(MODEL/'config.json')['rms_norm_eps']
    with np.load(OUT/'native.npz') as z,np.load(OUT/'fit.npz') as fit,np.load(OUT/'forecasts.npz') as pred:
        A=bits(z['a']);S=z['attr'];X=bits(z['x']);means=fit['mean_a'];raw={k:pred[k] for k in pred.files if k!='ids'}
        assert list(ids)==z['ids'].tolist()==fit['ids'].tolist()==pred['ids'].tolist()
    assert len(rows)==196 and len(fold)==49
    positions=[];maxloss=0.;maxdiff=0.
    for i,r in enumerate(rows):
        k=r['case_id'];o=orig[k]
        assert r['word']==o['token_text'][1] and r['output']==o['output']
        assert r['pre']==o['first'] and r['actual']==o['generated_ids'][0]
        candidates=[j for j,v in enumerate(rows) if v['frame']!=r['frame'] and fold[v['family']]!=fold[r['family']]]
        pool=[j for j in candidates if rows[j]['pre']==r['pre']]
        if len({rows[j]['family'] for j in pool})<4: pool=candidates
        assert pool==[ids[v] for v in r['training_ids']]
        assert np.array_equal(A[pool].astype('f8').mean(0).astype('f4'),means[i])
        assert np.array_equal(S[pool].astype('f8').mean(0).astype('f4'),raw['mean'][i])
        for method,score in r['scores'].items():
            e=S[i].astype('f8')-(raw[method][i] if method!='zero' else 0.)
            loss=np.linalg.norm(e)/np.sqrt(len(e))
            maxloss=max(maxloss,abs(loss-score['rmse']))
            j=score['worst_unit']
            assert j==int(np.abs(e).argmax()) and float(S[i,j])==score['worst_actual']
        if i not in (0,44,97,181): continue
        with np.load(FLOWER/o['source_batch']) as s: before=bits(s['before'][o['row']]).astype('f8')
        t,v=sorted(range(len(before)),key=lambda j:(-before[j],j))[:2]
        assert t==r['pre']
        frac=1/(1+np.exp(before[t]-before[v]))
        b=frac*gamma*(W[t].double().numpy()-W[v].double().numpy())
        x=X[i].astype('f8');rho=np.sqrt(np.mean(x*x)+eps)
        dy=b/rho-x*np.mean(x*b)/rho**3
        units=[0,5605,17407,r['scores']['one']['worst_unit']]
        independent=means[i,units]*(dy@D[:,units].double().numpy())
        error=float(np.max(np.abs(raw['one'][i,units]-independent)))
        maxdiff=max(maxdiff,error);positions.append(dict(case=k,units=units,max_abs=error))
    assert maxloss<1e-10 and maxdiff<1e-5
    res=read(OUT/'conclusion.json');metrics=res['groups']['all']['metrics']
    assert all(np.isclose(np.mean([r['scores'][k]['rmse'] for r in rows]),v['rmse'],rtol=1e-12) for k,v in metrics.items())
    save(OUT/'validation.json',dict(cases=len(rows),families=len(fold),no_family_or_frame_overlap=True,independent_loss=maxloss,
         binary_competitor_derivative_max=maxdiff,samples=positions,all_unit_forecasts='regenerated scores from stored raw vectors'))
    return rows,A,S,raw

def render():
    rows,A,S,guesses=verify(); records=[];blobs={};checks=[]
    examples=[next(i for i,r in enumerate(rows) if r['unique'] and r['pre']!=r['actual']),
              next(i for i,r in enumerate(rows) if not r['unique']),
              next(i for i,r in enumerate(rows) if r['name']=='Graderia scabra' and r['reference_error'])]
    methods=['full','one','mean','measured_A','known_target']
    for i,r in enumerate(rows):
        key=r['case_id'];records.append({k:r[k] for k in ['case_id','name','frame','prompt','input_ids','position','input_token','span','expected','word','output','pre','actual','learned','before_word','ties_before','ties_after']})
        data=np.stack([A[i],S[i],*[guesses[m][i] for m in methods]]).astype('<f4')
        blobs[key]=pack(data.tobytes())
        if i in examples:
            unit=r['scores']['full']['worst_unit']
            checks.append(dict(case=key,name=r['name'],unit=unit,values=data[:,unit].tolist(),
                word=r['word'],token=r['input_token'],position=r['position'],output=r['output']))
    encode=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    base=Path(__file__).with_name('colour_factor_view.html').read_text('utf8')
    # The projection, rotation and point selection are shared with the parent replay.
    projection=base[base.index('function paint()'):base.index('async function display()')]
    projection=projection.replace('!A||!active.native_valid','!A||!active').replace('!!active.scores','true').replace('A[i]*G[i]','S[i]')
    events=base[base.index('can.onpointerdown'):base.index("by('query').value=decodeURIComponent")]
    template=Path(__file__).with_name('flower_before_view.html').read_text('utf8')
    html=template.replace('/*STYLE*/',base[base.index('<style>')+7:base.index('</style>')]).replace('/*PROJECTION*/',projection).replace('/*EVENTS*/',events)
    (OUT/PAGE).write_text(html.replace('/*ROWS*/',encode(records)).replace('/*BINARY*/',encode(blobs)),encoding='utf8')
    save(OUT/'view-check.json',dict(cases=len(rows),examples=checks,methods=methods))
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[],measured=True) for r in rows])
    print('Verified',len(rows),'questions,',len(checks),'replay examples',flush=True)

if __name__=='__main__':render()
