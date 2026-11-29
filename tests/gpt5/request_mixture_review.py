"""Independent fold reconstruction, numerical oracle and same-case replay of the mixed forecast."""
import base64
import json
from pathlib import Path
import zlib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import rel_entr,softmax
from b29_cache_review import PAGE
from full_request_mixture_material import D, TRAIN, TRANSFER, read, save, lines, file_sha
from full_request_shift import ROOT
from full_request_shift_score import by_word
from lexicon_specificity_material import decode

def review():
    rows=lines(D/'case_results.jsonl');source=lines(TRANSFER/'case_results.jsonl');weights=read(D/'weight.json')
    assert len(rows)==len(source)==88
    for r,q in zip(rows,source):
        assert all(r[n]==value for n,value in q.items()) and bool(r.get('calibrated'))!=r['anchor']
    w=weights['value'];train_ids=read(D/'material-preview.json')['arm_cases']['fit'];fs=sorted(train_ids['word'])
    data=by_word(TRAIN)
    word=np.stack([decode(data[train_ids['word'][f]]) for f in fs]);color=np.stack([decode(data[train_ids['color'][f]]) for f in fs])
    probs=softmax(color,axis=1);P=np.empty_like(word);Q=np.empty_like(word)
    for j in range(len(fs)):
        rest=[i for i in range(len(fs)) if i!=j]
        fold_prior=np.average(probs[rest],axis=0)
        # The softmax removes any shared logit offset. No per-row centering in this calculation.
        fold_shift=np.average(color[rest],axis=0)-np.average(word[rest],axis=0)
        P[j]=fold_prior;Q[j]=softmax(word[j]+fold_shift)
    entropy=np.sum(probs*np.log(probs))/len(fs)
    def loss(x):return float(entropy-(probs*np.log((1-x)*P+x*Q)).sum()/len(fs))
    trial=minimize_scalar(loss,method='bounded',bounds=(0,1),options={'xatol':1e-12})
    x=min([0.,float(trial.x),1.],key=loss)
    assert abs(w-x)<2e-6 and abs(loss(w)-weights['mean_loss']['mixture'])<1e-10
    for fold,j in zip(lines(D/'folds.jsonl'),range(len(fs))):
        for label,f in [('constant',P[j]),('shift',Q[j]),('mixture',(1-w)*P[j]+w*Q[j])]:
            assert abs(rel_entr(probs[j],f).sum()-fold['loss'][label])<1e-9
    del P,Q,data,word,color,probs
    old=read(TRANSFER/'material.json');pairs=old['pairs'];peer=dict(pairs)|{b:a for a,b in pairs}
    byid={(r['id'],r['arm']):r for r in rows if not r['anchor']};bycase={r['case_id']:r for r in rows}
    released=by_word(TRANSFER/'color');full=by_word(TRANSFER/'word')|released;actuals={}
    with np.load(TRANSFER/'fit.npz') as z:prior=np.exp(z['constant']);delta=z['shift']
    with np.load(D/'forecast.npz') as z:ids=z['ids'].tolist();sealed=z['probability']
    ss=read(D/'scores.json');err=0.;checks=0;true_refs={}
    for j,k in enumerate(ids):
        r=byid[k,'color'];wc=byid[k,'word'];wrong=byid[peer[k],'word']
        actual=softmax(decode(full[r['case_id']]))
        shifted=softmax(decode(full[wc['case_id']])+delta);other=softmax(decode(full[wrong['case_id']])+delta)
        mixture=(1-w)*prior+w*shifted;wrongmix=(1-w)*prior+w*other
        err=max(err,float(np.max(abs(sealed[j]-mixture))))
        models=[mixture,prior,shifted,wrongmix]
        for label,prob in zip(('mixture','constant','shift','wrong_mixture'),models):
            m=ss[k]['models'][label];top=int(prob.argmax());first=r['first']
            assert top==m['top'] and (top==first)==m['exact'] and int(np.count_nonzero(prob>prob[first])+1)==m['rank']
            err=max(err,abs(float(rel_entr(actual,prob).sum())-m['kl']),abs(m['p_top']-prob[top]),abs(m['p_first']-prob[first]));checks+=1
        actuals[k]=[float(rel_entr(actual,p).sum()) for p in models]
        first=r['first'];true_refs[k]=[float(np.log(p[first])) for p in [actual,mixture,prior,shifted,wrongmix]]
    assert err<1e-9 and checks==168
    con=read(D/'conclusion.json');draw=np.random.default_rng(3269).choice(len(pairs),(30000,len(pairs)))
    a=np.stack([(np.array(actuals[u])+np.array(actuals[v]))/2 for u,v in pairs])
    for j,label in enumerate(('constant','shift','wrong_mixture'),1):
        gains=a[:,j]-a[:,0];ci=np.quantile(gains[draw].mean(1),[.025/3,1-.025/3])
        v=con['gains'][label];assert np.allclose([v['low'],v['high']],ci) and abs(v['mean']-gains.mean())<1e-9
    original=(TRANSFER/PAGE).read_text('utf8');start=original.index('\nconst d=')+len('\nconst d=')
    data,end=json.JSONDecoder().raw_decode(original[start:])
    assert original[start+end:].startswith(',get=id=>') and len(data['rows'])==88
    data['mixtureWeight']=w
    for r in data['rows']:
        q=bycase[r['case_id']]
        assert r['input_ids']==q['input_ids'] and r['generated']==q['generated'] and r['output']==q['output']
        assert zlib.decompress(base64.b64decode(data['raw'][q['case_id']]))==full[q['case_id']].tobytes()
        if not q['anchor']:r['calibrated']=q['calibrated']
    ordered=sorted(ss,key=lambda k:ss[k]['diagnostic']['kl_gain_vs_shift'])
    picked=[byid[ordered[0],'color'],byid[ordered[-1],'color'],byid[ordered[-1],'word'],next(r for r in rows if r['anchor'])]
    # Read every selected spatial anchor from the uncompressed, hashed parent shard.
    samplekeys={r['case_id'] for r in picked};checks3d={}
    for arm in ('word','color'):
        for fname,sha in read(TRANSFER/arm/'native.json')['files'].items():
            assert file_sha(TRANSFER/arm/fname)==sha
            with np.load(TRANSFER/arm/fname) as f:
                for j,k in enumerate(f['ids'].tolist()):
                    if k not in samplekeys:continue
                    r=bycase[k];v=true_refs.get(r['id']) if not r['anchor'] else None
                    forecast=None if v is None else dict(first=byid[r['id'],'color']['first'],truth=v[0],own=v[1],all=v)
                    checks3d[k]=dict(field={l:decode(f[l][j])[:,[0,401,5119]].tolist() for l in ('after20','after39')},
                            raw=float(decode(full[k])[r['first']]),forecast=forecast)
    assert samplekeys==set(checks3d)
    save(D/'view-check.json',dict(page=PAGE,weight=w,samples=[r['case_id'] for r in picked],checks=checks3d))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])
    script=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('full_request_shift_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',script)
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    save(D/'validation.json',dict(families=len(ids),rows=len(rows),training=len(fs),fit_scores=3*len(fs),independent_weight=x,lambda_error=abs(w-x),
         forecasts=sealed.size,kl_scores=checks,intervals=3,native_vocabularies=len(full),native_values=sum(t.size for t in full.values()),max_error=err,
         source_page_sha=file_sha(TRANSFER/PAGE)))
    print(read(D/'validation.json'),flush=True)

if __name__=='__main__':review()
