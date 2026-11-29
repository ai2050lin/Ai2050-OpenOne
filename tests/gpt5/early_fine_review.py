"""Recompute scores from archived inputs, and expose early raw coordinates in the replay."""
import base64
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from early_fine_history import D,ROOT,TARGET,NATIVE,read,save,file_sha
from early_fine_predict import kernels,nuisance,observed,FORMS,BASELINES
from unaided_colour_memory import lines
from b29_cache_review import PAGE

def review():
    rs=lines(D/'case_results.jsonl');by={r['case_id']:r for r in rs}
    old={r['case_id']:r for r in lines(TARGET/'case_results.jsonl')}
    meta=read(D/'material.json');table=meta['table'];cap=read(D/'capture.json')
    seal=read(D/'forecast-seal.json');con=read(D/'conclusion.json')
    assert len(rs)==len(by)==416 and all(r['input_ids']==old[k]['input_ids'] and r['generated']==old[k]['generated_ids'] and r['output']==old[k]['output'] for k,r in by.items())
    index,fit,G=kernels();evaluation=[index.index(k) for k in seal['held']];actual=[index[i] for i in fit]
    predictions={(r['case_id'],r['form']):r['predictions'] for r in lines(D/'forecasts.jsonl')}
    checks=0;maxdev=0
    for a in ('color','shape'):
        train=[old[table[k]['cases'][a]] for k in actual];test=[old[table[k]['cases'][a]] for k in seal['held']];hs=sorted({r['expected'] for r in train})
        for f in FORMS:
            x=nuisance(train,hs);y=observed(train,f);xt=nuisance(test,hs);yt=observed(test,f)
            xm=x.mean(0);ym=y.mean(0);u=x-xm
            coef=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])]),np.vstack([y-ym,np.zeros((u.shape[1],y.shape[1]))]),rcond=None)[0]
            Y=y-ym-u@coef;answer=yt-ym-(xt-xm)@coef
            for m in (*BASELINES,'base_state','state','pre'):
                if m=='mean':pred=np.tile(Y.mean(0),(len(test),1))
                else:
                    e,v=np.linalg.eigh(G[m][fit]);alpha=v@((v.T@(Y-Y.mean(0)))/(1+e)[:,None]);pred=G[m][evaluation]@alpha+Y.mean(0)
                ref=np.array([predictions[r['case_id'],f][m] for r in test]);err=np.mean((answer-pred)**2,axis=1)
                per=np.array([by[r['case_id']]['metrics'][f]['mse'][m] for r in test])
                dev=max(np.max(np.abs(pred-ref)),np.max(np.abs(err-per)),abs(err.mean()-con['panels'][a+'/'+f]['mean_errors'][m]))
                assert dev<1e-11,(a,f,m,dev);maxdev=max(maxdev,float(dev));checks+=len(test)
    raw={};raw_min=float('inf');raw_max=float('-inf')
    with np.load(D/'early-fields.npz') as mat:
        positions={k:j for j,k in enumerate(mat['ids'].tolist())}
        slices={f:mat[f] for f in ('state','pre','last','avg')}
        ncoords=0
        grouped=defaultdict(list)
        for key,src in cap['provenance'].items():grouped[src['file']].append((key,src['row']))
        for name,records in grouped.items():
            with np.load(NATIVE/name) as z:
                for key,i in records:
                    r=by[key];j=positions[r['id']];assert z['ids'][i]==key
                    for field,x in [('state',z['after20'][i,1]),('pre',z['after20'][i,0]),('last',z['embed'][i,1]),('avg',z['span_mean'][i])]:
                        assert np.array_equal(x,slices[field][j]);ncoords+=x.size
        for k,j in positions.items():
            raw[k]={}
            for f in ('state','pre','last'):
                bits=slices[f][j];raw[k][f]=base64.b64encode(bits.astype('<u2',copy=False).tobytes()).decode('ascii')
                vv=(bits.astype('uint32')<<16).view('float32');raw_min=min(raw_min,float(vv.min()));raw_max=max(raw_max,float(vv.max()))
    for r in rs:r['origin']=cap['provenance'].get(r['case_id'])
    selected=[]
    for a in ('color','shape'):
        cases=[r for r in rs if r['arm']==a and r['metrics']]
        selected+= [min(cases,key=lambda r:r['metrics']['pooled']['gain'])['case_id'],max(cases,key=lambda r:r['metrics']['pooled']['gain'])['case_id']]
    selected+= [r['case_id'] for r in rs if r['noun']=='fork' and not r['frame']]
    selected.append(next(r['case_id'] for r in rs if r['frame']))
    selected.append(next(r['case_id'] for r in rs if not r['frame'] and not r['metrics']))
    sel=list(dict.fromkeys(selected))
    anchor_values={}
    for key in sel:
        k=by[key]['shared_field']
        if k is None:continue
        j=positions[k];anchor_values[key]={}
        for i in (0,401,5119):
            anchor_values[key][str(i)]={tag:float((slices[field][j,i:i+1].astype('uint32')<<16).view('float32')[0]) for tag,field in [('state','state'),('pre','pre'),('embedding','last')]}
    save(D/'view-check.json',dict(page=PAGE,samples=sel,anchors=anchor_values));save(D/'lookup.json',[dict(name=r['noun'],id=r['case_id'],measured=True) for r in rs])
    vals=[v for r in rs if r['metrics'] for m in r['metrics'].values() for n in ('predicted','baseline','actual') for v in m[n]]
    data=json.dumps(dict(rows=rs,raw=raw,words=meta['words'],score_range=[min(vals)-.005,max(vals)+.005],raw_range=[raw_min-.01,raw_max+.01]),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('early_fine_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    result=dict(rows=len(rs),original_output=len(by),held_cases=sum(bool(r['metrics']) for r in rs),counterfactual_pairs=cap['prefix_pairs'],native_coordinate_checks=ncoords,prediction_checks=checks,max_error=maxdev)
    save(D/'validation.json',result);print(result,flush=True)
if __name__=='__main__':review()
