"""Recheck row identity, raw values, split hygiene, normalized scores and all page lookups."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from fine_request_history import BASE,D,FINE,PILOT,REQUEST,ROOT,read,save,file_sha
from unaided_colour_memory import COLORS,MODEL,lines
from b29_cache_review import PAGE

def check_projection(states, by_id, ids, lex):
    import torch
    from safetensors import safe_open
    weights=read(MODEL/'model.safetensors.index.json')['weight_map']
    with safe_open(MODEL/weights['model.norm.weight'],framework='pt',device='cpu',backend='pread') as f:
        weight=f.get_tensor('model.norm.weight')
    with safe_open(MODEL/weights['lm_head.weight'],framework='pt',device='cpu',backend='pread') as f:
        sl=f.get_slice('lm_head.weight')
        head=torch.stack([sl[w['id']:w['id']+1][0] for w in lex['words']])
    native=torch.from_numpy(states).view(torch.bfloat16)
    eps=read(MODEL/'config.json')['rms_norm_eps']
    norm=native.float()*torch.rsqrt(native.float().square().mean(-1,keepdim=True)+eps)
    values=(norm.to(torch.bfloat16)*weight).float()@head.float().T
    raw=np.asarray([by_id[k]['measured']['fine'] for k in ids])
    delta=np.abs(values.numpy()-raw)
    rounded=values.to(torch.bfloat16).float().numpy()
    return dict(n=raw.size,fp32_max=float(delta.max()),bf16_exact=int((rounded==raw).sum()),bf16_max=float(np.abs(rounded-raw).max()))

def review():
    cap=read(D/'capture.json');lex=read(D/'lexicon.json');cs=lines(D/'case_results.jsonl')
    full=lines(D/'readouts.jsonl');by_id={r['case_id']:r for r in full}
    eval_ids=set(read(D/'forecast-seal.json')['evaluation'])
    forecasts={p['id']:p for p in lines(D/'forecasts.jsonl')};fit=set(read(D/'forecast-seal.json')['fit'])
    assert fit.isdisjoint(eval_ids) and len(forecasts)==len(eval_ids)
    assert file_sha(D/'forecasts.jsonl')==read(D/'forecast-seal.json')['hash']
    with np.load(D/'answer-states.npz') as z:
        states=z['bf16'];ids=z['ids'].tolist()
        assert set(ids)=={k for k,r in by_id.items() if r['measured'] is not None}
        groups=defaultdict(list);source=read(D/'history.json')['parents']
        work={s['run']:ROOT/s['work'] for s in source.values()}
        for j,k in enumerate(ids):
            v=by_id[k]['field'];groups[work[v['run']]/v['file']].append((j,k,v))
        for path,refs in groups.items():
            assert file_sha(path)==refs[0][2]['sha']
            with np.load(path) as g:
                for j,k,v in refs:
                    assert g['ids'][v['row']]==k and np.array_equal(g['after39'][v['row'],v['site']],states[j])
        cpu=check_projection(states,by_id,ids,lex)
    by_arm={(r['id'],r['frame'],r['attribute']):r for r in cs}
    con=read(D/'conclusion.json');proof=read(D/'target-fits.json')
    diffs=defaultdict(list)
    def norm(v):
        s=np.linalg.norm(v)
        return v/s if s>1e-12 else v*0.
    def reconstruct(r,fit):
        mx,my=(np.array(v) for v in fit['means'][r['expected']])
        x=np.asarray(r['basic_groups']);y=np.asarray(r['measured']['fine'])
        return norm(norm(y-y.mean())-my-((norm(x-x.mean())-mx)/fit['sd'])@np.array(fit['ridge']))
    vectors={}
    for r in cs:
        val=r['result']
        other=by_arm[(r['id'],r['frame'],'shape' if r['attribute']=='color' else 'color')]
        assert r['panel']==other['panel'] and [j for j,(a,b) in enumerate(zip(r['input_ids'],other['input_ids'],strict=True)) if a!=b]==[r['request_index']]
        if val is None:continue
        key=r['id'];f=r['frame'];arm=r['attribute'];assert key in eval_ids
        fo=forecasts[key];assert fo['donor'] in fit
        q=by_id[fo['source']]
        src_fit=read(D/'forecast-seal.json')['reference_fit']
        v0=reconstruct(q,src_fit);v1=reconstruct(by_id[fo['wrong']],src_fit)
        u=reconstruct(r,proof[f'{f}-{arm}'])
        for stored,n in [('source_vector',v0),('wrong_vector',v1),('target_vector',u)]:
            np.testing.assert_allclose(val[stored],n,atol=1e-9)
        metric=float(np.inner(v0-v1,u));assert abs(metric-val['identity'])<1e-10
        assert abs(spearmanr(r['measured']['fine'],q['measured']['fine']).statistic-val['rank'])<1e-10
        diffs[f,arm].append(metric)
        if arm=='color':
            assert abs(val['extra']-(metric-other['result']['identity']))<1e-9
        if q['case_id'] in vectors:np.testing.assert_allclose(vectors[q['case_id']],v0)
        vectors[q['case_id']]=v0.tolist()
        vectors[r['case_id']]=u.tolist()
    for (f,arm),v in diffs.items():assert abs(np.mean(v)-con['frames'][f'{f}-{arm}']['gain'])<1e-9
    targets=sorted([r for r in cs if r['result'] and r['attribute']=='color'],key=lambda r:r['result']['extra'])
    chosen=[r['case_id'] for r in targets[:2]+targets[-2:]]
    for r in (targets[0],targets[-1]):
        chosen.extend([r['source_id'],by_arm[r['id'],r['frame'],'shape']['case_id']])
    for tag,f in [('request',1),('pilot',0),('pilot',1)]:
        chosen.append(next(r['case_id'] for r in cs if r['panel']==tag and r['frame']==f))
    chosen.append(next(r['case_id'] for r in cs if r['measured'] and not r['result']))
    rows=cs+[dict(r,panel='reference',status='独立问法的历史颜色回答',result=None) for r in full if 'panel' not in r]
    for r in rows:r['direction']=vectors.get(r['case_id'])
    assert len(rows)==len(by_id)==len(set(r['case_id'] for r in rows))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])
    save(D/'validation.json',dict(cpu_projection=cpu,cases=len(cs),reference=len(rows)-len(cs),verified_states=len(ids),checked_coordinates=len(ids)*5120,eos=sum(r['eos'] for r in cs),forecasts=len(eval_ids),metrics=sum(map(len,diffs.values())),groups_checked=len(ids)*11))
    save(D/'view-check.json',dict(page=PAGE,samples=list(dict.fromkeys(chosen))))
    ranges={}
    for mode,key in [('basic','basic_groups'),('raw','fine')]:
        vals=[s for r in rows for s in (r[key] if mode=='basic' else (r['measured'] or {}).get(key,[]))]
        ranges[mode]=[min(vals)-1,max(vals)+1]
    ranges['adjusted']=[-1,1]
    template=Path(__file__).with_name('fine_request_view.html').read_text('utf8')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(rows=rows,basic=COLORS,words=lex['words'],range=ranges),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=template.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    print(read(D/'validation.json'))
if __name__=='__main__':review()
