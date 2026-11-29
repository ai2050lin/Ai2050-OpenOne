"""Make source-only cross-frame forecasts, seal them, then score their held-family errors."""
from collections import Counter
import json
import sqlite3
import numpy as np
from fine_colour_history import D,PARENT,read,save,file_sha
from unaided_colour_memory import COLORS,lines,write_lines

METHODS=('own','wrong','colour_mean','global_mean','basic_only')
BASELINES=METHODS[1:]
VIEWS=('raw','centred')
def load_allowed(allowed):
    # Read only explicitly allowed rows into the numerical forecasting procedure.
    out={}
    with sqlite3.connect(':memory:') as db, (D/'token-values.jsonl').open(encoding='utf8') as fh:
        for row in fh:
            key=db.execute("select json_extract(?,'$.case_id')",(row,)).fetchone()[0]
            if key in allowed:out[key]=json.loads(row)
    assert set(out)==set(allowed)
    return out

def y(row,r):
    return np.asarray(row['fine'],dtype='float64')-row['basic'][COLORS.index(r)]

def x(row,r):
    g=np.asarray(row['group'],dtype='float64')
    return g-g[COLORS.index(r)]

def forecasts(items,links,matches,source):
    target=1-source
    train=[m for m in items if m['primary'] and m['split']=='discovery']
    test=[m for m in items if matches[m['noun']]['eligible']]
    fit_ids={links[m['noun'],f] for m in train for f in (0,1)}
    source_ids={links[m['noun'],source] for m in test}
    target_ids={links[m['noun'],target] for m in test}
    assert not target_ids.intersection(fit_ids|source_ids)
    data=load_allowed(fit_ids|source_ids)
    mu={};counts=Counter(m['R'] for m in train)
    def values(m,f,fn):return fn(data[links[m['noun'],f]],m['R'])
    for r,n in counts.items():
        g=[m for m in train if m['R']==r]
        mu[r]=[np.mean([values(m,f,fn) for m in g],axis=0) for f,fn in [(source,y),(target,y),(source,x)]]
    fit=[m for m in train if counts[m['R']]>=2]
    a=np.stack([values(m,source,y)-mu[m['R']][0] for m in fit]);b=np.stack([values(m,target,y)-mu[m['R']][1] for m in fit])
    scale=np.clip((a*b).sum()/max(1e-20,(a*a).sum()),0.,1.)
    bx=np.stack([values(m,source,x)-mu[m['R']][2] for m in fit])
    sd=bx.std(0);sd[sd<1e-9]=1.;bx=bx/sd
    coef=np.linalg.solve(bx.T@bx+np.eye(bx.shape[1]),bx.T@b)
    glob=np.mean([values(m,target,y) for m in train],axis=0);guess=[]
    for m in test:
        n=m['noun'];r=m['R'];donor=matches[n]['donor'];ms,mt,mx=mu[r]
        p=mt+scale*(values(m,source,y)-ms)
        d=mt+scale*(y(data[links[donor,source]],r)-ms)
        bpred=mt+(values(m,source,x)-mx)/sd@coef
        guess.append(dict(noun=n,direction=source,target_id=links[n,target],source_id=links[n,source],
            donor=donor,forecasts={k:v.tolist() for k,v in zip(METHODS,[p,d,mt,glob,bpred])}))
    name=f'forecast-from-{source}.jsonl';write_lines(D/name,guess)
    return dict(source=source,target=target,sha=file_sha(D/name),source_test_ids=sorted(source_ids),test_target_ids=sorted(target_ids),
        fit_ids=sorted(fit_ids),slope=float(scale),families=len(test),training=len(train),fit_covariance=len(fit))

def lost(p,t,centred):
    delta=p-t
    if centred:delta=delta-delta.mean(axis=-1,keepdims=True)
    return np.sqrt(np.mean(delta**2,axis=-1))

def evaluate():
    cap=read(D/'capture.json')
    if not cap['passed']:
        raise ValueError('Archive numerical discrepancy before interpreting new logits')
    qs=lines(D/'panel.jsonl');items=lines(D/'items.jsonl')
    lex=read(D/'lexicon.json');matches=read(D/'matches.json')
    links={(q['noun'],q['frame']):q['case_id'] for q in qs}
    proofs=[forecasts(items,links,matches,f) for f in (0,1)]
    save(D/'forecast-seal.json',proofs)
    data=load_allowed({q['case_id'] for q in qs});meta={m['noun']:m for m in items}
    native={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    names=sorted(n for n,m in matches.items() if m['eligible'])
    colours=np.array([meta[n]['R'] for n in names])
    sets=[np.flatnonzero(colours==c) for c in sorted(set(colours))]
    rng=np.random.default_rng(3259)
    boot=rng.integers(len(names),size=(50000,len(names))) if names else np.empty((0,0),int)
    shuffles=np.tile(np.arange(len(names)),(3999,1))
    for ix in sets:shuffles[:,ix]=np.stack([rng.permutation(ix) for _ in range(3999)])
    results={};details={};pvalues=[]
    for f,proof in enumerate(proofs):
        path=D/f'forecast-from-{f}.jsonl';assert file_sha(path)==proof['sha']
        preds={r['noun']:r for r in lines(path)}
        if not names:continue
        t=np.array([y(data[links[n,1-f]],meta[n]['R']) for n in names])
        preds_arr={m:np.array([preds[n]['forecasts'][m] for n in names]) for m in METHODS}
        for vi,mode in enumerate(VIEWS):
            loss={k:lost(v,t,vi) for k,v in preds_arr.items()};summary={}
            for k in BASELINES:
                diff=loss[k]-loss['own'];means=diff[boot].mean(-1)
                bounds=np.quantile(means,[.025/8,1-.025/8])
                summary[k]=dict(gain=float(diff.mean()),interval=bounds.tolist(),positive=int((diff>0).sum()),negative=int((diff<0).sum()))
            results[f'{f}-{mode}']=dict(rmse={k:float(v.mean()) for k,v in loss.items()},comparisons=summary)
            for i,n in enumerate(names):details.setdefault(links[n,1-f],{})[mode]={k:float(v[i]) for k,v in loss.items()}
            if vi:
                table=lost(preds_arr['own'][None,:,:],t[:,None,:],True)
                actual=float(loss['own'].mean())
                null=table[np.arange(len(names))[None,:],shuffles].mean(axis=1)
                p=float((1+np.sum(null<=actual+1e-12))/(1+len(null)));pvalues.append(p)
                results[f'{f}-{mode}']['shuffle']=dict(p=p,own=actual,shuffle_mean=float(null.mean()))
    comparisons=[v for f in (0,1) if f'{f}-centred' in results for v in results[f'{f}-centred']['comparisons'].values()]
    adequate=len(names)>=24 and len(sets)>=3 and len(lex['words'])>=12
    passed=adequate and len(comparisons)==8 and all(v['gain']>=.05 and v['interval'][0]>0 for v in comparisons) and max(pvalues)<=.025
    fs=[{r['target_id']:r for r in lines(D/f'forecast-from-{f}.jsonl')} for f in (0,1)]
    rec=[]
    for q in qs:
        k=q['case_id'];n=q['noun'];m=meta[n];r=native[k];meas=data[k]
        guess=fs[1-q['frame']].get(k)
        rec.append(dict(q,sense=m['sense'],R=m['R'],source=r['source'],free=r['text'],generated_ids=r['ids'],eos=r['eos'],human=m['human'],
          match=matches[n],primary=m['primary'],split=m['split'],measured=meas,margin=y(meas,m['R']).tolist(),
          fine_first=lex['words'][int(np.argmax(meas['fine']))]['word'],forecast=guess,errors=details.get(k)))
    write_lines(D/'case_results.jsonl',rec)
    con=dict(run=read(D/'registration.json')['id'],calibrated=True,count=len(names),hues=dict(Counter(colours.tolist())),terms=len(lex['words']),adequate=adequate,
             forecasts=proofs,results=results,passed=bool(passed),true_fine=sum(r['measured']['first'] in {w['id'] for w in lex['words']} for r in rec),
             excluded=dict(Counter(reason for m in matches.values() for reason in m['reasons'])))
    save(D/'conclusion.json',con)
    print('Families',len(names),'fine words',len(lex['words']),'primary gate',passed,flush=True)
