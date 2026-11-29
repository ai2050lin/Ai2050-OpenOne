"""Seal forecasts and both sources of each prediction before reading the held targets."""
from collections import defaultdict
import numpy as np
from request_delta_history import D,EARLY,read,save,file_sha
from early_fine_predict import kernels,normalize,observed,rows_for,FORMS
from unaided_colour_memory import write_lines

CONTROLS=('offset','category','length','spelling','last','avg','base','state','color','shape','both_arms')
def floats(bits):return (bits.astype('uint32')<<16).view('float32').astype('float64')

def design():
    ids,fit,G=kernels();meta=read(D/'material.json')['table']
    with np.load(D/'paired-fields.npz') as z:
        assert ids==z['ids'].tolist()
        colour=floats(z['color']);shape=floats(z['shape'])
    for n,X in [('color',colour),('shape',shape),('delta',colour-shape)]:
        u=normalize(X-X[fit].mean(0));G[n]=u@u[fit].T
    G['both_arms']=G['base']/2+(G['color']+G['shape'])/4
    G['paired']=.5*(G['base']+G['delta'])
    held=[i for i,k in enumerate(ids) if meta[k]['held']]
    return ids,fit,G,held

def strata(keys,table,strict):
    groups=defaultdict(list)
    for j,k in enumerate(keys):
        t=table[k];group=(t['site'][-1],t['end_token'])
        if strict:group+=(t['category'],)
        groups[group].append(j)
    return list(groups.values())

def predict():
    ids,fit,G,idx=design();mat=read(D/'material.json');table=mat['table']
    held=[ids[i] for i in idx];fkeys=[ids[i] for i in fit]
    keys={key for k in fkeys for key in table[k]['cases'].values()};training={r['case_id']:r for r in rows_for(keys)};assert set(training)==keys
    train={a:[training[table[k]['cases'][a]] for k in fkeys] for a in ('color','shape')}
    strict=strata(held,table,True);donors={held[i]:held[g[(j+1)%len(g)]] for g in strict if len(g)>1 for j,i in enumerate(g)}
    forecasts=[];parts={};offsets={}
    for f in FORMS:
        Y=observed(train['color'],f)-observed(train['shape'],f);mean=Y.mean(0);train_y=Y-mean
        offsets[f]=mean.tolist();methods=dict(offset=np.tile(mean,(len(held),1)))
        for n in (*CONTROLS[1:],'delta','paired'):
            K=G[n];alpha=np.linalg.solve(K[fit]+np.eye(len(fit)),train_y)
            methods[n]=K[idx]@alpha+mean
            if n=='paired':
                b=G['base'][idx]@alpha/2+mean;s=G['delta'][idx]@alpha/2
                parts[f]=dict(base=b.tolist(),delta=s.tolist())
        for j,k in enumerate(held):
            wrong=donors.get(k);pred={n:v[j].tolist() for n,v in methods.items()}
            if wrong:
                assert wrong!=k and table[k]['category']==table[wrong]['category'] and table[k]['site'][-1]==table[wrong]['site'][-1]
                pred['wrong']=(b[j]+s[held.index(wrong)]).tolist()
            forecasts.append(dict(id=k,form=f,cases=table[k]['cases'],wrong=wrong,predictions=pred))
    write_lines(D/'forecasts.jsonl',forecasts);save(D/'components.json',dict(terms=parts,mean=offsets,donors=donors))
    save(D/'forecast-seal.json',dict(fit=fkeys,held=held,active_training_cases=sorted(keys),forecast=file_sha(D/'forecasts.jsonl'),parts=file_sha(D/'components.json'),early_source=file_sha(EARLY/'early-fields.npz'),late_source=file_sha(D/'paired-fields.npz')))
    print('Sealed',len(forecasts),'family/form forecasts; strictly matched peers:',len(donors),flush=True)
