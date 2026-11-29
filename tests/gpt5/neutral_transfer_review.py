"""Recover the original logits and independently compute the pair effects as Pearson correlations."""
from collections import Counter
import json
from math import comb
from pathlib import Path
import numpy as np
from b29_cache_review import PAGE
from lexicon_specificity_material import originals, decode
from neutral_lexicon_transfer_material import D, PREVIOUS, TARGET, ROOT, read, save, file_sha, lines

GROUPS=('fine','control1','control2','control3')
def review():
    rows=lines(D/'case_results.jsonl');pairs=lines(D/'pairs.jsonl');by={r['case_id']:r for r in rows}
    spec=read(D/'lexicons.json');con=read(D/'conclusion.json');pop=read(PREVIOUS/'population.json');seal=read(D/'seal.json')
    old={r['case_id']:r for r in lines(TARGET/'case_results.jsonl')}
    assert len(by)==len(rows)==520 and len(pairs)==21
    for k,r in by.items():
        assert all(r[f]==old[k][f] for f in ('prompt','input_ids','output','eos')) and r['generated']==old[k]['generated_ids']
    with np.load(D/'word-field.npz') as z:
        order=z['words'].tolist();keys=z['cases'].tolist();hi=z['title_indices'].tolist()
        small={c:(a,b) for c,a,b in zip(keys,z['lower'],z['title'])}
    word_ids={w:spec['features'][w]['id'] for w in order}
    low=[word_ids[w] for w in order];ti=[spec['features'][order[j]]['upper'][0] for j in hi]
    exact=0;maxerr=0.;rawrange=[None,None];vrange=[None,None];rangecon=[-.01,.01];rangecorr=[-.01,.01]
    def expand(r,v):
        lo=float(np.min(v));up=float(np.max(v))
        r[0]=lo if r[0] is None else min(r[0],lo);r[1]=up if r[1] is None else max(r[1],up)
    for k,bits in originals(keys):
        a,b=small[k];assert np.array_equal(bits[low],a) and np.array_equal(bits[ti],b)
        x=decode(bits);z=np.logaddexp.reduce(x);maxerr=max(maxerr,abs(z-old[k]['first_logz']));r=by[k]
        x0,x1=decode(a),decode(b);assert np.max(np.abs(x0-z-r['logps']['lower']))<1e-9
        assert np.max(np.abs(x1-z-np.array(r['logps']['title'],dtype=float)[hi]))<1e-9
        exact+=a.size+b.size
        r['raw_lower']=x0.tolist();r['raw_title']=[None]*len(order)
        for j,v in zip(hi,x1):r['raw_title'][j]=float(v)
        expand(rawrange,np.r_[x0,x1]);expand(vrange,np.r_[x0-z,x1-z])
    ids=sorted(pop['table']);fit=[j for j,k in enumerate(ids) if pop['table'][k]['fit']];pos={k:i for i,k in enumerate(ids)}
    refs={r['id']:r['case_id'] for r in rows if r['panel']=='reference'}
    boot=np.random.default_rng(3265).choice(len(pairs),size=(30000,len(pairs)),replace=True)
    check=0;contrib_checks=0;native_hits={}
    for form,support in [('lower',spec['groups']['fine']),('title',seal['title'])]:
        gains={}
        for group in GROUPS:
            ws=[spec['groups'][group][spec['groups']['fine'].index(w)] for w in support]
            cols=[order.index(w) for w in ws]
            X=[];Y=[]
            for k in ids:
                t=pop['table'][k]
                def get(key):return np.array([by[key]['logps'][form][i] for i in cols])
                delta=get(t['cases']['color'])-get(t['cases']['shape'])
                ref=get(refs[k])
                X.append(delta-delta.mean());Y.append(ref-ref.mean())
            X=np.array(X);Y=np.array(Y)
            for arr in (X,Y):
                avg=sum(arr[fit])/len(fit)
                sd=np.sqrt(sum((arr[fit]-avg)**2)/len(fit))
                arr-=avg;arr/=sd
            gains[group]=[]
            for rec in pairs:
                names=[rec['a'],rec['b']];i,j=[pos[k] for k in names]
                corr=np.corrcoef(np.stack((X[i],X[j],Y[i],Y[j])))
                adv=[corr[0,2]-corr[0,3],corr[1,3]-corr[1,2]]
                gain=np.mean(adv);maxerr=max(maxerr,abs(rec['metrics'][form][group]-gain));gains[group].append(gain);check+=1
                for k,value in zip(names,adv):
                    m=by[refs[k]]['metrics'][form][group]
                    for case in pop['table'][k]['cases'].values():assert m==by[case]['metrics'][form][group]
                    maxerr=max(maxerr,abs(value-m['gain']),abs(sum(m['word_contributions'])-value))
                    expand(rangecon,m['word_contributions']);expand(rangecorr,m['request']+m['reference']+m['peer_reference'])
                    contrib_checks+=len(m['word_contributions'])
        for g in GROUPS:
            a=np.asarray(gains['fine']);x=a if g=='fine' else a-np.asarray(gains[g])
            ci=np.quantile(x[boot].mean(1),[.025/4,1-.025/4]);n=sum(np.abs(x)>1e-10);wins=sum(x>1e-10)
            prob=sum(comb(int(n),k) for k in range(int(wins),int(n)+1))/2**int(n)
            v=con['forms'][form]['contrasts'][g];maxerr=max(maxerr,abs(ci[0]-v['low']),abs(ci[1]-v['high']),abs(prob-v['p']),abs(x.mean()-v['mean']))
    assert maxerr<1e-9 and check==168
    chosen=[]
    for find in [('scissors','shape'),('kangaroo','color'),('washing machine','shape')]:
        chosen.append(next(r['case_id'] for r in rows if r['noun']==find[0] and r['panel']=='request' and r['frame']==0 and r['arm']==find[1]))
    chosen+=[next(r['case_id'] for r in rows if r['panel']=='reference' and r['metrics']),
             next(r['case_id'] for r in rows if not r['metrics'] and r['logps']),next(r['case_id'] for r in rows if r['frame'])]
    save(D/'view-check.json',dict(page=PAGE,samples=chosen,anchors={k:by[k].get('raw_lower',[None]*len(order))[order.index('silver')] for k in chosen}))
    for group in GROUPS:
        native_hits[group]={f:sum(r['first_text'] in [w if f=='lower' else w.title() for w in spec['groups'][group]] for r in rows if r['metrics']) for f in ('lower','title')}
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],measured=True) for r in rows])
    save(D/'validation.json',dict(questions=len(rows),names=len(ids),raw_fields=len(keys),full_vocab_values=len(keys)*151936,
        raw_word_values=exact,pair_method_form_checks=check,word_contributions=contrib_checks,max_error=maxerr,actual_first=native_hits,
        eligible_cases=sum(bool(r['metrics']) for r in rows),missing=dict(Counter(r['missing'] for r in rows if r['missing']))))
    d=dict(rows=rows,order=order,groups=spec['groups'],features=spec['features'],title=seal['title'],refs=refs,pairs=pairs,
           ranges=dict(raw=rawrange,logp=vrange,profiles=rangecorr,contributions=rangecon))
    js=json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('neutral_transfer_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    print(read(D/'validation.json'),flush=True)


if __name__=='__main__':review()
