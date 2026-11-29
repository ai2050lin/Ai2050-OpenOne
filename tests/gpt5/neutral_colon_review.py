"""Join sealed forecasts to heldout outcomes, independently check BF16 vocab, serve same-question 3D."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from neutral_colon_second import D,ROOT,CACHE,COLORS,read,rows,write_rows,save,file_sha
from neutral_colon_score import evaluate,CATEGORIES,outcome,METHODS
from b29_cache_review import bf16,PAGE
from long_color_binding import MODEL

def review():
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    data=rows(D/'case_results.jsonl');idx={x['case_id']:x for x in data}
    cap=read(D/'capture.json');ch=cap['choices'];punct=read(CACHE/'capture.json')['punctuation_ids']
    frozen=read(D/'forecast-seal.json');assert frozen['sha256']==file_sha(D/'blind-forecasts.jsonl')
    fc={x['case_id']:x['forecast'] for x in rows(D/'blind-forecasts.jsonl')}
    out=evaluate(data);assert all(x['forecast']==fc[x['case_id']] for x in data if x['split']=='holdout' and x['measured'])
    vis={k:[] for k in idx};err=0.;counts=Counter()
    for n in cap['files']:
        which=n.split('-')[0]
        with np.load(D/n) as z:
            field=z['logits']
            for i,k in enumerate(z['ids'].tolist()):
                r=idx[k];assert r[which+'_field']==dict(file=n,row=i)
                val=bf16(field[i]).astype(float);assert np.isfinite(val).all()
                win=int(val.argmax());score=float(val[win]);p=np.exp(val-score);p/=p.sum()
                val[win]=-np.inf;nxt=int(val.argmax());score2=float(val[nxt])
                # The CUDA first-step and second-step fields are shown as independently decoded values.
                vis[k].extend([[1 if which=='first' else 2,rank,v,repr(t.decode([j]))+' · token '+str(j)] for rank,j,v in [(1,win,score),(2,nxt,score2)]])
                counts[which]+=1
                if which=='first':
                    assert win==r['first_calibration']['top']
                    continue
                m=r['second'];assert (win,score,nxt,score2)==(m['top'],m['winner'],m['runner'],m['runner_logit'])
                assert outcome(win,t.decode([win]),ch)==r['actual_class']
                pc=np.array([p[ids].sum() for ids in ch]);err=max(err,float(abs(pc-m['colour_mass']).max()))
                probs=[*pc,float(p[punct].sum())];probs.append(max(0.,1-sum(probs)));r['probs']=probs
    assert err<1e-10 and counts['second']==cap['new_second']+cap['reused_second']
    panels={}
    for split in ('discovery','holdout'):
        rq=[r for r in data if r['split']==split and r['measured']]
        panels[split]=dict(classes=dict(Counter(r['actual'] for r in rq)),ties=sum(r['second']['tied'] for r in rq),free_available=sum(bool(r['continued_text']) for r in rq),
                           colour_ref_correct=sum(r['matches_reference'] is True for r in rq),colour_ref_wrong=sum(r['matches_reference'] is False for r in rq),
                           colour_ref_ambiguous=sum(r['actual_class']<11 and r['reference_unique'] is None for r in rq),noncolour=sum(r['actual_class']>=11 for r in rq))
    words=Counter(r['second']['word'] for r in data if r['measured'] and r['actual_class']>=11)
    examples=[];used=set()
    def sample(label,condition):
        options=[r for r in data if r['split']=='holdout' and r['measured'] and r['case_id'] not in used and condition(r)]
        if options:
            r=min(options,key=lambda r:r['case_id']);examples.append(dict(case=r['case_id'],noun=r['noun'],role=label));used.add(r['case_id'])
    def best(r,m):return int(np.argmax(r['forecast']['p'][m]))
    sample('身份命中、类别基线失误',lambda r:'matched' in r['forecast']['p'] and r['actual_class']==best(r,'identity')!=best(r,'category'))
    sample('身份失误、类别基线命中',lambda r:'matched' in r['forecast']['p'] and r['actual_class']==best(r,'category')!=best(r,'identity'))
    sample('第二步未直接报色',lambda r:r['actual_class']>=11)
    sample('模型色与外部众数不同',lambda r:r['matches_reference'] is False)
    sample('首选并列',lambda r:r['second']['tied'])
    if not examples:
        for r in data[:2]:examples.append(dict(case=r['case_id'],noun=r['noun'],role='材料'))
    rows_for_view=[]
    for r in data:
        r['points']=sorted(vis[r['case_id']],key=lambda v:(v[0],v[1]))
        if r['split']=='holdout' and 'forecast' not in r:r['forecast']=fc[r['case_id']]
        rows_for_view.append({k:r[k] for k in ('case_id','noun','sense','prompt','split','second','reason','continued_text','reason_for_no_long_answer','points')} |
                             dict(source=r.get('source'),forecast=r.get('forecast'),probs=r.get('probs')))
    write_rows(D/'case_results.jsonl',data);out.update(run=cap['run'],stage='completed',output_panels=panels,noncolour_tokens=dict(words),examples=examples)
    save(D/'conclusion.json',out)
    save(D/'validation.json',dict(full_vocab_check=dict(counts),max_colour_probability_error=err,predictions_verified=len(fc),first_forms=cap['token_forms'],all_recorded_fields_linked=True))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=r['measured']) for r in data])
    save(D/'view-check.json',dict(page=PAGE,n=len(data),examples=examples))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    tpl=Path(__file__).with_name('neutral_colon_view.html').read_text('utf8')
    db=json.dumps(dict(rows=rows_for_view,labels=CATEGORIES),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (D/PAGE).write_text(tpl.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',db)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    print(json.dumps({k:v for k,v in out.items() if k!='noncolour_tokens'},ensure_ascii=False),flush=True)

if __name__=='__main__':review()
