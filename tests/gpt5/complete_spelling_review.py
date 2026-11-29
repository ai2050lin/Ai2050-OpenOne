"""Recompute every complete word score from BF16 logits and verify family comparisons."""
import hashlib
import json
from pathlib import Path
import numpy as np
from complete_spelling_history import D,ROOT,REQUEST,read,save
from unaided_colour_memory import lines
from fine_request_score import residuals
from b29_cache_review import PAGE

def review():
    spec=read(D/'material.json');cap=read(D/'capture.json');assert cap['passed']
    rows=lines(D/'case_results.jsonl');by={r['case_id']:r for r in rows};comparisons=lines(D/'family-metrics.jsonl')
    errors=[];tokens=0;source=read(D/'forecast-seal.json');fit=source['discovery']
    for name in cap['files']:
        with np.load(D/name) as z:
            assert z['states'].shape==(len(z['ids']),5,5120)
            for j,k in enumerate(z['ids'].tolist()):
                row=by[k];assert row['full_field']==dict(file=name,row=j) and hashlib.sha256(z['first'][j].tobytes()).hexdigest()==row['vocab_sha']
                def probabilities(bits):
                    values=(bits.astype('uint32')<<16).view('float32').astype('float64')
                    return values-np.logaddexp.reduce(values,axis=-1)[...,None]
                one=probabilities(z['first'][j]);two=probabilities(z['second'][j])
                for f,seqs in spec['sequences'].items():
                    for wi,ids in enumerate(seqs):
                        v=one[ids[0]]
                        if len(ids)==2:
                            c=spec['indices'].index(wi);entry=row['conditional'][c]
                            errors.extend([abs(entry['first_logp']-v),abs(entry['next_logp']-two[c,ids[1]]),abs(row['scores']['wrong'][wi]-v-two[c,spec['wrong'][c]]),abs(row['scores']['first'][wi]-v)])
                            v+=two[c,ids[1]]
                        errors.append(abs(row['scores'][f][wi]-v));tokens+=1
    assert max(errors)<1e-9
    preds={(r['identity'],r['form']):r for r in lines(D/'forecasts.jsonl')}
    metrics={};arms={}
    for a in ('color','shape'):
        for f in ('lower','title','first','wrong'):
            arms[a,f]=residuals({r['id']:dict(expected=r['expected'],measured=dict(fine=r['scores'][f],group=r['basic_groups'])) for r in rows if r['panel']=='request' and r['attribute']==a and r['scores']},fit)[0]
    for x in comparisons:
        f,g=x['direction'].split('-');k=x['identity'];p=preds[k,f];assert p['other']==x['control'] and p['source']==x['source']
        t=arms[x['arm'],g][k];v=np.inner(t,np.subtract(p['own'],p['wrong']))
        assert abs(v-x['advantage'])<1e-12;metrics.setdefault(x['case'],[]).append(x)
    arms=[x for x in comparisons if x['direction']=='lower-title' and x['arm']=='color']
    keys=[min(arms,key=lambda x:x['advantage'])['case'],max(arms,key=lambda x:x['advantage'])['case']]
    keys.extend(r['case_id'] for r in rows if r['noun']=='fork' and r['scores'])
    keys+= [cap['anchors'][0]['case'],next(r['case_id'] for r in rows if not r['scores'])]
    keys=list(dict.fromkeys(keys))
    for r in rows:r['metrics']=metrics.get(r['case_id'],[])
    save(D/'lookup.json',[dict(name=r['noun'],id=r['case_id'],measured=True) for r in rows])
    save(D/'view-check.json',dict(page=PAGE,samples=keys))
    scores=[v for r in rows if r['scores'] for vec in r['scores'].values() for v in vec]
    d=json.dumps(dict(rows=rows,spec=spec,range=[min(scores)-1,max(scores)+1]),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('complete_spelling_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',d)
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    summary=dict(cases=len(by),measured=cap['rows'],native_sequences=cap['forced'],scores=tokens,max_score_error=max(errors),family_recomputed=len(comparisons),anchors=len(cap['anchors']),names=len({r['noun'] for r in rows}))
    save(D/'validation.json',summary);print(summary)
if __name__=='__main__':review()
