"""Verify archived BF16 fields independently of the GPU scorer and build same-case replay."""
import base64
from collections import Counter
import json
from pathlib import Path
import numpy as np
from b29_colour_cache import D, ROOT, MODES, TITLE, read, rows, save
from b29_cache_metrics import summarize

PAGE = '物品原值-3D.html'
LABELS = dict(first='首步校准', parent_second='旧第二步原值', sham='同值回写',
              physical='跨布局原值恢复', native_donor='正常缓存移植',
              head_reproduced='直接阻断与移植一致', rotate_reproduced='直接旋转与移植一致')

def bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)

def logprob(x):
    y = x.astype(np.float64) - float(x.max())
    return y - np.log(np.exp(y).sum())

def vocab_verify(cases, capture, folder=D):
    by_id = {r['case_id']:r for r in cases}
    seen = set()
    pairs = [('native','noop'), ('restored','native_cache'), ('native','native_cache'),
             ('head_cache','head_full'), ('rotate_cache','rotate_full')]
    differences = {a+'/'+b:[] for a,b in pairs}
    worst = 0.
    for name in capture['files']:
        with np.load(folder/name) as z:
            for i, key in enumerate(z['ids'].tolist()):
                r = by_id[key]
                assert key not in seen and r['source_file']==name and r['source_row']==i
                seen.add(key)
                base = z['native'][i]
                raw = {a:base if a=='native' else np.bitwise_xor(base, z[a][i]) for a in MODES}
                origin = bf16(base)
                lp = logprob(origin)
                for a,words in raw.items():
                    x = bf16(words)
                    m = r['metrics'][a]
                    zlog = logprob(x)
                    kl = float(np.exp(lp) @ (lp-zlog))
                    e = max(abs(kl-m['kl']),abs(np.exp(zlog[capture['punctuation_ids']]).sum()-m['punct_mass']))
                    worst = max(worst,e)
                    assert e < 1e-10 and int(np.sum(x!=origin))==m['changed_logits']
                    best = int(x.argmax())
                    score = float(x[best])
                    x[best] = -np.inf
                    second = int(x.argmax())
                    assert [best,score,second,float(x[second])]==[m['top'],m['winner'],m['runner'],m['runner_logit']]
                for a,b in pairs:
                    differences[a+'/'+b].append(int(np.count_nonzero(raw[a]!=raw[b])))
    assert seen == set(by_id)
    return dict(full_vocab_rows=len(seen)*len(MODES),worst_error=worst,
                vocab_mismatches={k:dict(exact=v.count(0),min=min(v),max=max(v)) for k,v in differences.items()})

def run():
    cases=rows(D/'case_results.jsonl')
    qs=rows(D/'questions.jsonl')
    assert [q['case_id'] for q in qs]==[r['case_id'] for r in cases]
    capture=read(D/'capture.json')
    validation=vocab_verify(cases,capture)
    passed={k:sum(r['checks'][k] for r in cases) for k in LABELS}
    counts=summarize(cases)
    con=dict(run=capture['run'],cases=len(cases),senses=len({r['sense'] for r in cases}),
             checks=passed,panels=counts,primary_pass=counts['primary']['pass_gate'] and counts['holdout']['pass_gate'],
             eligible=sum(r['eligible'] for r in cases),cache_layout_exact={a:sum(r['hidden_layout_equal'][i] for r in cases) for i,a in enumerate(('native','head','rotate'))})
    validation['checks']=passed
    samples=[]
    view=[]
    layer_values={}
    with np.load(D/'prompt-cache.npz') as z:
        assert z['ids'].tolist()==[q['case_id'] for q in qs] and z['layers'].tolist()==list(range(30,40))
        cache=z['kv']; heads=bf16(z['head128'])
        assert cache.shape==(len(cases),10,3,2,8,128) and heads.shape==(len(cases),2,128)
        for r,packed in zip(cases,cache,strict=True):
            k=r['case_id'];v=bf16(packed)
            assert np.isfinite(v).all()
            layer_values[k]={a:np.linalg.norm((v[:,i]-v[:,0]).reshape(10,2,-1),axis=-1).tolist() for i,a in [(1,'head'),(2,'rotate')]}
            missing=[LABELS[n] for n,ok in r['checks'].items() if not ok]
            view.append({k:r[k] for k in ('case_id','noun','sense','prompt','frame','first','eligible','metrics')} |
                        dict(missing=missing,cache=base64.b64encode(packed.astype('<u2',copy=False).tobytes()).decode('ascii')))
            if r['noun'] in ('hill','gravel') and r['frame']==1:
                for l,a,f,g,ch in ((30,0,0,0,5),(34,1,0,2,64),(39,2,1,7,127)):
                    samples.append(dict(case=k,layer=l,arm=a,field=f,group=g,channel=ch,value=float(v[l-30,a,f,g,ch])))
    save(D/'cache-summary.json',dict(order='B30–39, [K after RoPE,V], L2 relative to native at prompt final',cases=layer_values))
    save(D/'validation.json',validation);save(D/'conclusion.json',con)
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=True) for r in cases])
    save(D/'view-check.json',dict(page=PAGE,samples=samples,cases=len(cases)))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    tpl=Path(__file__).with_name('b29_cache_view.html').read_text('utf8')
    data=json.dumps(dict(rows=view,tokens=read(D/'tokens.json')),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=tpl.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    print('Verified',validation,flush=True)

if __name__=='__main__':
    run()
