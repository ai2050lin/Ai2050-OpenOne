"""Verify the native word-form fields, retained and shuffled effects, and assemble the standalone replay."""
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from fine_spelling_history import D,FINE,REQUEST,ROOT,read,save,file_sha
from unaided_colour_memory import lines
from b29_cache_review import PAGE

def review():
    spec=read(D/'spelling.json');rows=lines(D/'case_results.jsonl');by={r['case_id']:r for r in rows}
    cap=read(D/'capture.json');con=read(D/'conclusion.json');metrics=lines(D/'family-metrics.jsonl')
    assert all(file_sha(D/n)==h for n,h in cap['artifacts'].items())
    align=defaultdict(list);sourcevec={(r['key'],r['identity']):r for r in lines(D/'source-forecasts.jsonl')}
    assert file_sha(D/'source-forecasts.jsonl')==read(D/'forecast-seal.json')['sha']
    sums=defaultdict(dict);by_arm=defaultdict(dict)
    for v in metrics:
        k=v['case_id'];tar=by[k];src=by[v['source']];wrong=by[v['wrong']]
        assert tar['id']==src['id']!=wrong['id'] and tar['expected']==wrong['expected'] and src['family_id']!=wrong['family_id']
        tag=v['panel']+'/'+v['subset']+'/'+v['source_form'];pr=sourcevec[tag,v['identity']]
        assert (v['source'],v['wrong'])==(pr['source'],pr['wrong'])
        assert abs((v['own']-v['other'])-v['gain'])<1e-10
        inds=[spec['words'].index(w) for w in (spec['common'] if v['subset']=='primary' else spec['all_four'])]
        def extract(r,f):
            if f=='pooled':return np.logaddexp.reduce([[r['values'][s][j] for j in inds] for s in spec['forms']],axis=0)
            return [r['values'][f][j] for j in inds]
        u,t=extract(src,v['source_form']),extract(tar,v['target_form']);rho=spearmanr(u,t).statistic
        assert np.isclose(rho,v['rank'],atol=1e-10)
        form=v['source_form']+'-'+v['target_form']
        sums[v['panel'],form,v['arm']][v['identity']]=v['gain']
        by_arm[v['panel'],form,v['identity']][v['arm']]=v['gain']
        if v['subset']=='primary':align[k].append(v)
    def extra(tag,form,name,arm):
        va=by_arm[tag,form,name]
        return va[arm] if arm!='additional' else va['color']-va['shape']
    baseline={}
    for (tag,form,arm),d in sums.items():
        assert np.isclose(np.mean(list(d.values())),con['panels'][tag][form]['arms'][arm]['gain'])
    for tag,table in con['panels'].items():
        part={}
        for a,b in [('lower','title'),('title','lower')]:
            name=a+'-'+b
            if name not in table:continue
            same=b+'-'+b
            family=sorted(sums[tag,name,'color'])
            for metric in table[name]['measures']:
                val=np.array([extra(tag,name,k,metric)-extra(tag,same,k,metric) for k in family])
                rng=np.random.default_rng(3261)
                draws=rng.integers(len(family),size=(30000,len(family)))
                ci=np.quantile(val[draws].mean(1),[.025/8,1-.025/8])
                part[name+'/'+metric]=dict(mean=float(val.mean()),ci=ci.tolist(),positive=int((val>0).sum()))
                assert abs(val.mean()-(table[name]['measures'][metric]['mean']-table[same]['measures'][metric]['mean']))<1e-10
        baseline[tag]=part
    save(D/'same-spelling-control.json',baseline)
    all_ids=set();tested=0
    with np.load(D/'word-field.npz') as z:
        order={int(idx):j for j,idx in enumerate(z['token_ids'])}
        for key,bits in zip(z['ids'].tolist(),z['bf16'],strict=True):
            r=by[key];value=(bits.astype('uint32')<<16).view('float32')
            for form in spec['forms']:
                for j,w in enumerate(spec['words']):
                    v=spec['mapping'][w][form];ret=r['values'][form][j]
                    if v['id'] is None:assert ret is None
                    else:
                        assert ret==value[order[v['id']]];tested+=1
            all_ids.add(key)
    assert len(all_ids)==cap['measured_rows']
    genuine={tuple(r['input_ids']):r['unique_id'] for r in rows}
    assert len(genuine)==cap['unique'] and len(by)==len(rows)
    cov=defaultdict(Counter)
    for r in rows:
        r['metrics']=align[r['case_id']]
        assert r['unique_id']==genuine[tuple(r['input_ids'])]
        for form,record in r['outcomes'].items():
            for word in spec['words']:
                s=spec['mapping'][word][form]
                assert (word in record['exact'])==(r['eos'] and r['output']==s['text'])
                assert (word in record['first'])==(r['first']==s['id'])
            if r['unique_id']==r['case_id']:
                cov[form].update({k:int(bool(v)) for k,v in record.items()})
    assert all(dict(cov[f])==con['coverage']['唯一输入']['forms'][f] for f in spec['forms'])
    flags=[r for r in metrics if r['panel']=='request-0' and r['source_form']=='lower' and r['target_form']=='title' and r['arm']=='shape']
    sample=sorted(flags,key=lambda r:r['gain'])
    picked=[r['case_id'] for r in sample[:2]+sample[-2:]]
    for key in [('fork','request','color'),('fork','request','shape'),('fork','reference','color'),('aluminium foil','survey','color'),('beer','survey','color')]:
        found=next((r['case_id'] for r in rows if (r['noun'],r['panel'],r['attribute'])==key and r['values']),None)
        if found:picked.append(found)
    picked.extend(next(r['case_id'] for r in rows if r['panel']==p and not r['values']) for p in ('request','pilot'))
    save(D/'view-check.json',dict(page=PAGE,samples=list(dict.fromkeys(picked))))
    save(D/'validation.json',dict(full_case_rows=len(by),unique_input=len(genuine),score_entries=tested,rows_with_logits=len(all_ids),
        calibrated_sha=cap['reprojected'],rank_checks=len(metrics),source_vectors=len(sourcevec),calibrated=True))
    save(D/'lookup.json',[dict(name=r['noun'],id=r['case_id'],measured=True) for r in rows])
    vs=[v for r in rows if r['values'] for f in spec['forms'] for v in r['values'][f] if v is not None]
    data=json.dumps(dict(spec=spec,rows=rows,range=[min(vs)-1,max(vs)+1]),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=Path(__file__).with_name('fine_spelling_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    print(read(D/'validation.json'),flush=True)
if __name__=='__main__':review()
