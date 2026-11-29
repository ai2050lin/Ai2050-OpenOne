"""Audit each lexical exclusion, cross-check original logits and render the study replay."""
import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import logsumexp
from tokenizers import Tokenizer
from b29_cache_review import PAGE
from lexicon_specificity_history import D, PREVIOUS, REQUEST, TARGET, ROOT, read, save
from lexicon_specificity_material import senses, decode, originals, bin_noun
from unaided_colour_memory import MODEL, lines


def review():
    pop=read(D/'population.json');lex=read(D/'lexicons.json');con=read(D/'conclusion.json')
    rows=lines(D/'case_results.jsonl');original={r['case_id']:r for r in lines(TARGET/'case_results.jsonl')}
    assert len({r['case_id'] for r in rows})==len(rows)==520 and all(r['case_id'] in original for r in rows)
    for r in rows:
        src=original[r['case_id']]
        assert all(src[k]==r[k] for k in ['prompt','input_ids','output','eos']) and r['generated']==src['generated_ids']
    totals=np.zeros(151936)
    for _,bits in originals(lex['fit_ref']):
        x=decode(bits);totals+=x-logsumexp(x)
    totals/=len(lex['fit_ref'])
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'));dictionary=senses();targets=pop['words']
    questions=lines(TARGET/'questions.jsonl');blocked=set(targets)|set(read(REQUEST/'lexicon.json')['basic'])
    blocked.update(r['word'] for r in read(REQUEST/'lexicon.json')['excluded'])
    for q in questions:blocked.update(re.findall('[a-z]+',q['prompt'].lower()))
    pool=[]
    for w,entry in dictionary.items():
        if not entry['common'] or entry['denied'] or w in blocked:continue
        one=tk.encode(w,add_special_tokens=False).ids
        cap=tk.encode(w.title(),add_special_tokens=False).ids
        if len(one)==1 and len(cap) in (1,2):
            pool.append((w,entry,len(cap),float(totals[one[0]])))
    funnel={}
    for w in targets:
        ref=lex['features'][w];gap=abs(totals[ref['id']]-ref['reference_logp']);assert gap<1e-12
        by_form=[r for r in pool if abs(len(w)-len(r[0]))<=1 and r[2]==len(ref['upper'])]
        by_pos=[r for r in by_form if bool(r[1]['a'])==ref['a'] and bin_noun(r[1]['n'])==bin_noun(ref['n'])]
        ranked=sorted((abs(v-ref['reference_logp']),name) for name,_,_,v in by_pos)
        usable=[v for v in ranked if v[0]<=2.25]
        n=sum(v['eligible'][w] for v in lex['audit'].values());assert n==len(usable),(w,n,len(usable))
        funnel[w]=dict(form_count=len(by_form),pos_count=len(by_pos),freq_count=n,nearest=ranked[:3])
    save(D/'match-audit.json',dict(words=funnel,possible_three_upper=sum(v['freq_count']>=3 for v in funnel.values()),disjoint_pairs=pop['pairs']))
    rawrows=[r for r in rows if r['logps']]
    by={r['case_id']:r for r in rows}
    ncheck=0;values=[];rawvals=[];maxerr=0.
    with np.load(D/'raw-words.npz') as z:
        native={k:decode(x) for k,x in zip(z['cases'].tolist(),z['bf16'])};order=z['words'].tolist()
    assert set(native)=={r['case_id'] for r in rawrows}
    for key,bits in originals(native):
        one=decode(bits);src=by[key]
        assert native[key].tolist()==one[[lex['features'][w]['id'] for w in order]].tolist()
        expected=np.logaddexp.reduce(one)
        for f in ('lower','title'):
            for i,w in enumerate(order):
                ids=([lex['features'][w]['id']] if f=='lower' else lex['features'][w]['upper'])
                score=src['logps'][f][i]
                if len(ids)>1:assert score is None;continue
                maxerr=max(maxerr,abs(one[ids[0]]-expected-score));ncheck+=1
                values.append(score);rawvals.append(one[ids[0]])
        src['native_lower']=native[key].tolist()
    assert maxerr<1e-9
    selected=[next(r['case_id'] for r in rows if r['logps'] and r['panel']=='reference'),
              next(r['case_id'] for r in rows if r['logps'] and r['arm']=='color' and r['panel']=='request'),
              next(r['case_id'] for r in rows if r['logps'] and r['arm']=='shape'),
              next(r['case_id'] for r in rows if r['peer'] and not r['frame']),
              next(r['case_id'] for r in rows if r['frame'])]
    save(D/'lookup.json',[dict(name=r['noun'],id=r['case_id'],measured=True) for r in rows])
    save(D/'view-check.json',dict(page=PAGE,samples=selected,raw_coffee={k:float(native[k][order.index('coffee')]) for k in selected if k in native}))
    save(D/'validation.json',dict(questions=len(rows),names=len(pop['table']),word_scores=ncheck,max_error=maxerr,
                                  fields=len(native),exact_native=len(native)*len(order),checked_constraints=len(funnel),possible_without_buckets=sum(v['freq_count']>=3 for v in funnel.values())))
    # Reuse the small case catalog, omitting paired raw arrays already shown by their actual prompts.
    data=dict(rows=rows,word_order=order,groups=lex['groups'],features={w:{k:v for k,v in info.items() if k!='noun_senses'} for w,info in lex['features'].items()},
              audit=lex['audit'],funnel=funnel,support=lex['support'],range=[min(values)-.02,max(values)+.02],raw_range=[min(rawvals)-.02,max(rawvals)+.02])
    js=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('lexicon_specificity_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    print(read(D/'validation.json'),flush=True)


if __name__=='__main__':
    review()
