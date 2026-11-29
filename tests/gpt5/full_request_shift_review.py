"""Independently verify every distribution and join a selected token back to its native fields."""
import base64
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np
from scipy.special import rel_entr, softmax, logsumexp
from tokenizers import Tokenizer
from b29_cache_review import PAGE
from full_request_shift import D, TRAIN, MODEL, ROOT, read, save, file_sha, lines
from full_request_shift_score import by_word, ARMS, MODELS
from lexicon_specificity_material import decode

def packed(arr):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(arr).tobytes(),6)).decode('ascii')

def review():
    rows=lines(D/'case_results.jsonl');rmap={q['case_id']:q for q in rows};material=read(D/'material.json')
    pair={a:b for a,b in material['pairs']}|{b:a for a,b in material['pairs']}
    by={(q['id'],q['arm']):q['case_id'] for q in rows if not q['anchor']}
    train=by_word(TRAIN);tq=[r for r in lines(TRAIN/'questions.jsonl') if r['condition'] in ARMS]
    arms={a:{r['id']:decode(train[r['case_id']]) for r in tq if r['condition']==a} for a in ARMS}
    keys=sorted(arms['word']);assert set(keys)==set(arms['color']) and len(keys)==53
    deltas=np.stack([arms['color'][k]-arms['word'][k] for k in keys]);delta=np.mean(deltas,axis=0);delta-=delta.mean()
    mean_prob=np.mean([softmax(arms['color'][k]) for k in keys],axis=0)
    with np.load(D/'fit.npz') as f:
        assert np.max(abs(f['shift']-delta))<1e-10 and np.max(abs(np.exp(f['constant'])-mean_prob))<1e-12
        ds=f['shift'].copy();constant=f['constant'].copy()
    cs=read(D/'forecast-seal.json')
    assert cs['sha256']==file_sha(D/'forecast.npz')==read(D/'color'/'opened.json')['forecast']
    with np.load(D/'forecast.npz') as f:
        predictions={k:l for k,l in zip(f['ids'].tolist(),f['logp'])}
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'));raw={};fields={};anchors={};word_count=0;coord_count=0
    rngs={'raw':[0.,0.],'forecast':[0.,0.],'field':[0.,0.]}
    def extend(kind,x):
        r=rngs[kind];r[0]=min(float(x.min()),r[0]);r[1]=max(float(x.max()),r[1])
    for arm in ARMS:
        folder=D/arm
        for k,bits in by_word(folder).items():
            x=decode(bits);r=rmap[k];assert r['first']==int(np.argmax(x)) and np.isfinite(x).all()
            raw[k]=bits;word_count+=bits.size;extend('raw',x);r['raw_logz']=float(logsumexp(x))
            r['input_tokens']=[tk.decode([i],skip_special_tokens=False) for i in r['input_ids']]
            r['generated_tokens']=[tk.decode([i],skip_special_tokens=False) for i in r['generated']]
        for n,h in read(folder/'native.json')['files'].items():
            assert file_sha(folder/n)==h
            with np.load(folder/n) as z:
                for i,k in enumerate(z['ids'].tolist()):
                    fields[k]={}
                    for layer in ('after20','after39'):
                        f=z[layer][i];assert f.shape==(4,5120)
                        v=decode(f);extend('field',v);fields[k][layer]=[packed(s) for s in f];coord_count+=v.size
                        anchors.setdefault(k,{})[layer]=v[:,[0,401,5119]].tolist()
    assert len(raw)==len(fields)==len(rows)==88
    maxerr=0.;numbers=0;vk={};bypair=lines(D/'paired-results.jsonl')
    for k,lp in predictions.items():
        wk,ck=by[k,'word'],by[k,'color'];wp=by[pair[k],'word'];w,c,wrong=[decode(raw[n]) for n in (wk,ck,wp)]
        expected=softmax(c);own=w+delta;other=wrong+delta;models=[softmax(own),softmax(w),mean_prob,softmax(other)]
        assert hashlib.sha256(lp.tobytes()).hexdigest()==cs['per_family'][k]
        est=own-logsumexp(own);maxerr=max(maxerr,float(np.max(abs(lp-est))))
        assert np.argmax(lp)==np.argmax(own);numbers+=len(lp)
        rec=rmap[ck]['models'];assert rec==rmap[wk]['models']
        for label,p in zip(MODELS,models):
            a=rec[label];kl=float(rel_entr(expected,p).sum())
            maxerr=max(maxerr,abs(kl-a['kl']));assert int(p.argmax())==a['top'] and a['exact']==(a['top']==rmap[ck]['first'])
            extend('forecast',np.log(p))
        extend('forecast',np.log(expected))
        for case in [wk,ck]:
            rmap[case].update(wordcase=wk,colourcase=ck,wrongcase=wp,
                own_norm=float(logsumexp(w+ds)),wrong_norm=float(logsumexp(wrong+ds)))
        vk[ck]=dict(first=rmap[ck]['first'],own=float(lp[rmap[ck]['first']]),truth=float(np.log(expected[rmap[ck]['first']])))
    assert numbers==42*151936 and maxerr<1e-9
    actual=read(D/'conclusion.json');boot=np.random.default_rng(3268).choice(21,(30000,21),replace=True)
    for label in MODELS[1:]:
        g=np.array([np.mean([rmap[by[k,'color']]['models'][label]['kl']-rmap[by[k,'color']]['models']['shift']['kl'] for k in (a,b)]) for a,b in material['pairs']])
        assert np.allclose(g,[r['gains'][label] for r in bypair])
        ci=np.quantile(g[boot].mean(axis=1),[.025/3,1-.025/3]);assert np.allclose(ci,actual['gains'][label]['ci'])
    grades=sorted(vk,key=lambda k:rmap[k]['models']['shift']['kl'])
    selected=[grades[0],grades[-1],rmap[grades[-1]]['wordcase'],next(q['case_id'] for q in rows if q['anchor'])]
    cfg=dict(page=PAGE,samples=selected,checks={k:dict(raw=float(decode(raw[k])[rmap[k]['first']]),field=anchors[k],forecast=vk.get(rmap[k].get('colourcase'))) for k in selected})
    save(D/'view-check.json',cfg)
    save(D/'validation.json',dict(questions=len(rows),pairs=len(material['pairs']),forecasts=len(predictions),sealed_coordinates=numbers,
        native_logits=word_count,field_coordinates=coord_count,score_checks=len(predictions)*4,error=maxerr,training=len(keys),checked_intervals=3))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])
    d=dict(rows=rows,ranges=rngs,raw={k:packed(v) for k,v in raw.items()},fields=fields,
        shift=packed(ds),constant=packed(constant),tokens=[tk.decode([i],skip_special_tokens=False) for i in range(151936)])
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('full_request_shift_view.html').read_text('utf8')
    data=json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (D/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    print(read(D/'validation.json'),flush=True)

if __name__=='__main__':review()
