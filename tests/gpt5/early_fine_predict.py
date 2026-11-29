"""Seal all noun-only forecasts using training labels and past-position features."""
from collections import Counter
import json
import numpy as np
from early_fine_history import D,TARGET,read,save,file_sha
from unaided_colour_memory import write_lines
FORMS=('pooled','lower','title','first')
BASELINES=('mean','category','spelling','length','avg','last','base','base_pre','base_last')

def rows_for(keys):
    tags={b'{"case_id":'+json.dumps(k).encode('ascii'):k for k in keys}
    with (TARGET/'case_results.jsonl').open('rb') as f:
        for line in f:
            head=line.split(b',',1)[0]
            if head in tags:
                r=json.loads(line);assert r['case_id']==tags[head];yield r

def normalize(mat):
    return mat/np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)

def dirs(mat):
    mat=np.array(mat,dtype=np.float64);return normalize(mat-mat.mean(1,keepdims=True))

def observed(rs,form):
    mat=[np.logaddexp(r['scores']['lower'],r['scores']['title']) if form=='pooled' else r['scores'][form] for r in rs]
    return dirs(mat)

def nuisance(rs,hues):
    return np.hstack((np.array([[r['expected']==h for h in hues] for r in rs],dtype='float64'),dirs([r['basic_groups'] for r in rs])))

def make_targets(rs,form):
    hues=sorted({r['expected'] for r in rs});X=nuisance(rs,hues);Y=observed(rs,form);xbar=X.mean(0);ybar=Y.mean(0)
    A=X-xbar;coef=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(Y-ybar))
    return Y-(A@coef+ybar),dict(hues=hues,xbar=xbar.tolist(),ybar=ybar.tolist(),coef=coef.tolist())

def targets(rs,form,fit):
    return observed(rs,form)-(nuisance(rs,fit['hues'])-fit['xbar'])@np.array(fit['coef'])-fit['ybar']

def kernels():
    table=read(D/'material.json')['table']
    with np.load(D/'early-fields.npz') as z:
        ids=z['ids'].tolist();fields={k:((z[k].astype('uint32')<<16).view('float32') if k!='avg' else z[k]) for k in ('last','avg','pre','state')}
    fit=np.array([i for i,k in enumerate(ids) if table[k]['fit']]);allcats=sorted({table[ids[i]]['category'] for i in fit})
    grams=[Counter((w+'  ')[i:i+3] for i in range(len(w))) for k in ids for w in ['  '+table[k]['noun'].casefold()]]
    vocab=sorted({g for i in fit for g in grams[i]})
    fields['spelling']=[[v[g] for g in vocab] for v in grams]
    fields['category']=[[table[k]['category']==c for c in allcats] for k in ids]
    lengths=np.array([[len(table[k]['span']),len(table[k]['noun']),table[k]['site'][1]] for k in ids],dtype='float64')
    fields['length']=lengths/np.maximum(lengths[fit].std(0),1.)
    grams_out={}
    for n,x in fields.items():
        m=np.asarray(x,dtype='float64');m=normalize(m-m[fit].mean(0));grams_out[n]=m@m[fit].T
    g=grams_out
    g['base']=np.mean([g[x] for x in ('avg','last','length','category','spelling')],axis=0)
    for x in ('state','pre','last'):g['base_'+x]=(g['base']+g[x])/2
    return ids,fit,g

def forecast():
    table=read(D/'material.json')['table'];ids,fit,G=kernels();fitids=[ids[i] for i in fit]
    held=[k for k in ids if table[k]['held']];index=[ids.index(k) for k in held]
    allowed={v for k in fitids for v in table[k]['cases'].values()}
    rows={r['case_id']:r for r in rows_for(allowed)};assert set(rows)==allowed
    predictions=[];coefs={};external={}
    for a in ('color','shape'):
        train=[rows[table[k]['cases'][a]] for k in fitids]
        for f in FORMS:
            Y,params=make_targets(train,f);coefs[a+'/'+f]=params;ybar=Y.mean(0);pred={}
            pred['mean']=np.tile(ybar,(len(held),1))
            for n,K in G.items():
                coef=np.linalg.solve(K[fit]+np.eye(len(fit)),Y-ybar)
                pred[n]=K[index]@coef+ybar
                if n=='base_state':
                    external[a+'/'+f]=dict(base=(G['base'][index]@coef/2+ybar).tolist(),state=(G['state'][index]@coef/2).tolist())
            for j,k in enumerate(held):
                predictions.append(dict(id=k,case_id=table[k]['cases'][a],arm=a,form=f,predictions={n:v[j].tolist() for n,v in pred.items()}))
    write_lines(D/'forecasts.jsonl',predictions);save(D/'frozen-fits.json',dict(nuisance=coefs,permutation=external))
    save(D/'forecast-seal.json',dict(train=fitids,held=held,train_cases=sorted(allowed),source=file_sha(D/'early-fields.npz'),
        predictions=file_sha(D/'forecasts.jsonl'),training_parameters=file_sha(D/'frozen-fits.json')))
    print('Sealed',len(predictions),'forecasts (arm, spelling, family), from',len(allowed),'training cases.',flush=True)
