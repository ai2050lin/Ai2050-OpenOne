"""Use equal-budget dual-target readouts on two disjoint archived discovery cohorts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from collections import Counter,defaultdict
from datetime import datetime
from math import comb
import re
import numpy as np
from real_object_color_material import COLORS
from unaided_colour_score import floatbits
from unaided_bilingual_score import extract
from unaided_dual_target import TRAIN,TEST,OUT,ENTRY,read,lines,save,file_sha,write_lines

LANG=('English','Chinese')
FIELDS=('before20','write20','after20','after39')
BASE=('prior','category','static_last','static_mean')
MAIN='after39/3'

def log(text):
    msg=datetime.now().isoformat(timespec='seconds')+' '+text;print(msg,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as fp:fp.write(msg+'\n')

def fields(folder):
    q=lines(folder/'questions.jsonl');meta=read(folder/'native.json')
    index=np.array([i for i,r in enumerate(q) if r.get('ask','English')=='English'])
    native={k:[] for k in (*FIELDS,'embed','span_mean')};ids=[]
    for n,h in meta['files'].items():
        assert file_sha(folder/n)==h
        with np.load(folder/n,allow_pickle=False) as t:
            ids+=t['ids'].tolist()
            sel=np.where(np.isin(t['ids'],[q[i]['case_id'] for i in index]))[0]
            for k in native:
                a=t[k][sel]
                native[k].append(a if k=='span_mean' else floatbits(a))
    assert ids==[r['case_id'] for r in q]
    q=[q[i] for i in index];data={k:np.concatenate(v) for k,v in native.items()}
    pos={(r['family_id'],r['frame'],r['language']):i for i,r in enumerate(q)}
    for (fam,f,l),i in pos.items():
        if l!='English':continue
        j=pos[fam,f,'Chinese'];a,b=q[i],q[j]
        assert a['sites']==b['sites'] and [k for k,(x,y) in enumerate(zip(a['input_ids'],b['input_ids'],strict=True)) if x!=y]==[a['sites'][2]]
        assert all(np.array_equal(data[k][i,:2],data[k][j,:2]) for k in FIELDS)
    x={'static_last':data['embed'][:,0],'static_mean':data['span_mean']}
    for field in FIELDS:
        for p in range(4):x[f'{field}/{p}']=data[field][:,p]
    return q,x,pos

def answers(folder):
    records=lines(folder/'case_results.jsonl');raw=lines(folder/'native-answers.jsonl')
    table={}
    for r,g in zip(records,raw,strict=True):
        assert r['case_id']==g['case_id'] and r['output']==g['output'] and r['generated_ids']==g['generated_ids']
        if r.get('ask','English')!='English':continue
        hue,lang,reason=extract(r['output'],r['eos'])
        assert hue==r['hue'] and lang==r['output_language'] and (lang==r['language'])==r['format_ok']
        table[r['case_id']]=r
    return table

def ridge(train,test):
    a=train.astype('d');b=test.astype('d');m=a.mean(0);a-=m;b-=m
    a/=np.linalg.norm(a,axis=1,keepdims=True).clip(1e-10)
    b/=np.linalg.norm(b,axis=1,keepdims=True).clip(1e-10)
    h=np.linalg.solve(a@a.T+np.eye(len(a)),a@b.T).T
    return h-h.mean(1,keepdims=True)+1/len(a)

def svd_predict(train,test,y):
    center=train.mean(0,dtype='d');a=train-center;b=test-center
    a/=np.sqrt(np.maximum(1e-20,(a*a).sum(1)))[:,None];b/=np.sqrt(np.maximum(1e-20,(b*b).sum(1)))[:,None]
    u,s,v=np.linalg.svd(a,full_matrices=False);prior=y.mean(0)
    return ((b@v.T)*(s/(s*s+1)))@u.T@(y-prior)+prior

def native_predictions(tq,x,ti,eq,z,train_answers):
    rows={q['case_id']:{} for q in eq};fits=[];errors=[]
    for f in (0,1):
        families=sorted({r['family_id'] for r in tq if r['frame']==1-f})
        families=[g for g in families if all(train_answers[tq[ti[g,1-f,l]]['case_id']]['format_ok'] for l in LANG)]
        assert len(families)>=12
        for l in LANG:
            held=[j for j,r in enumerate(eq) if (r['frame'],r['language'])==(f,l)]
            for arm,trainlang in [('same',l),('cross',next(v for v in LANG if v!=l))]:
                ix=[ti[g,1-f,trainlang] for g in families]
                tar=[[tq[i]['expected'],train_answers[tq[i]['case_id']]['hue']] for i in ix]
                Y=np.concatenate([np.eye(len(COLORS))[[COLORS.index(r[t]) for r in tar]] for t in (0,1)],axis=1)
                fits.append(dict(frame=f,test_language=l,training_language=trainlang,arm=arm,n=len(ix),
                    families=families,ids=[tq[i]['case_id'] for i in ix],class_counts=[dict(Counter(r[t] for r in tar)) for t in (0,1)]))
                for feature in (*x,'prior','category'):
                    if feature=='prior':h=np.full((len(held),len(ix)),1/len(ix))
                    elif feature=='category':
                        h=np.array([[float(tq[i]['category']==eq[j]['category']) for i in ix] for j in held])
                        h[h.sum(1)==0]=1;h/=h.sum(1,keepdims=True)
                    else:h=ridge(x[feature][ix],z[feature][held])
                    score=h@Y
                    if feature==MAIN:errors.append(float(np.max(abs(score-svd_predict(x[feature][ix],z[feature][held],Y)))))
                    assert np.allclose(h.sum(1),1)
                    for j,v in zip(held,score,strict=True):
                        cid=eq[j]['case_id'];human,actual=np.split(v,2)
                        rows[cid].setdefault(arm,{})[feature]=[human.tolist(),actual.tolist()]
    assert len(errors)==8 and max(errors)<1e-7
    return rows,fits,max(errors)

def sign_tail(n,k,p):
    return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))

def power(n):
    threshold=next((i for i in range(n+1) if sign_tail(n,i,.5)<=.05),n+1)
    return sign_tail(n,threshold,.8)

def two_margins(pred,r):
    h,a=COLORS.index(r['reference']),COLORS.index(r['hue'])
    return np.array([pred[0][h]-pred[0][a],pred[1][a]-pred[1][h]])

def primary(rows):
    g=defaultdict(list)
    for r in rows:
        if r['format_ok'] and r['reference']!=r['hue']:g[r['family']].append(r)
    table=[]
    for family,rs in sorted(g.items()):
        margin={k:np.mean([two_margins(r['prediction']['same'][k],r) for r in rs],0) for k in (MAIN,*BASE)}
        u,v=margin[MAIN];best=max(BASE,key=lambda k:margin[k].mean())
        gain=(u+v)/2-margin[best].mean()
        table.append(dict(family=family,noun=rs[0]['noun'],n=len(rs),U=u,V=v,S=(u+v)/2,gain=gain,best=best,
             baselines={k:float(margin[k].mean()) for k in BASE},cases=[r['case_id'] for r in rs]))
    keys=['U','V','S','gain'];vals=np.array([[r[k] for k in keys] for r in table]).reshape(-1,4)
    n=len(table);mu=vals.mean(0).tolist() if n else [None]*4
    nz=sum(abs(r['gain'])>1e-10 for r in table);pos=sum(r['gain']>1e-10 for r in table)
    nmin=next(n for n in range(1,100) if power(n)>=.8)
    ok=nz>=nmin and power(nz)>=.8
    ci=None
    if n:
        rng=np.random.default_rng(3204);idx=rng.integers(n,size=(10000,n));ci=np.quantile(vals[idx].mean(1),[.025,.975],axis=0).tolist()
    p=sign_tail(nz,pos,.5) if nz else None
    return table,dict(keys=keys,mean=mu,ci=ci,n=n,nonzero=int(nz),positive=int(pos),min_n=nmin,
        power=power(nz),design_ok=bool(ok),nominal_p=p,pass_gate=bool(ok and mu[0]>0 and mu[1]>0 and mu[3]>=.02 and p<=.05))

def measure(rows):
    summary={}
    for arm in ('same','cross'):
        summary[arm]={}
        for k in rows[0]['prediction'][arm]:
            fam=defaultdict(list);cf=[np.zeros((11,11),dtype=int) for _ in range(4)];counts=[0]*4
            for r in rows:
                targets=[r['reference'],r['hue'] if r['format_ok'] else None]
                pred=[int(np.argmax(v)) for v in r['prediction'][arm][k]]
                hits=[]
                for i,(j,t) in enumerate(((0,0),(1,0),(0,1),(1,1))):
                    target=targets[t]
                    if target is None:hits.append(None);continue
                    ti=COLORS.index(target);cf[i][ti,pred[j]]+=1
                    hit=int(ti==pred[j]);counts[i]+=hit;hits.append(hit)
                fam[r['family']].append(hits)
            mean=[]
            for i in range(4):
                by=[[h[i] for h in hs if h[i] is not None] for hs in fam.values()]
                mean.append(float(np.mean([np.mean(v) for v in by if v])))
            summary[arm][k]=dict(hits=counts,family_mean=mean,confusion=[c.tolist() for c in cf])
    return summary

def analyse():
    assert read(OUT/'registration.json')['state']=='running'
    for n,h in read(OUT/'protocol.json')['analysis']['selection']['dependencies'].items():assert file_sha(ENTRY.with_name(n))==h
    log('1/4 核对两批原场与 token 前缀。')
    tq,x,ti=fields(TRAIN);eq,z,ei=fields(TEST)
    assert not {r['family_id'] for r in tq}&{r['family_id'] for r in eq}
    log('2/4 只用训练端答词拟合，在读入评估端答词前写下所有预测。')
    preds,fits,err=native_predictions(tq,x,ti,eq,z,answers(TRAIN))
    save(OUT/'predictions-before-scoring.json',preds);save(OUT/'training-folds.json',fits)
    ph=file_sha(OUT/'predictions-before-scoring.json');preds=read(OUT/'predictions-before-scoring.json')
    log('3/4 连接 80 条实际答词，按物名等权复核分歧。')
    table=answers(TEST);rows=[];peer=Counter()
    for q in eq:
        r=table[q['case_id']].copy();r['prediction']=preds[q['case_id']]
        other=eq[ei[q['family_id'],q['frame'],next(l for l in LANG if l!=q['language'])]]
        twin=table[other['case_id']]
        r['other_language']=dict(case=twin['case_id'],output=twin['output'],valid=twin['format_ok'],hue=twin['hue'])
        if twin['format_ok']:
            peer['reference_n']+=1;peer['reference_hits']+=int(twin['hue']==r['reference'])
            if r['format_ok']:
                peer['actual_n']+=1;peer['actual_hits']+=int(twin['hue']==r['hue'])
        rows.append(r)
    fams,main=primary(rows);overall=measure(rows);perlang={l:measure([r for r in rows if r['language']==l]) for l in LANG}
    result=dict(run=read(OUT/'registration.json')['id'],provenance=read(TEST/'conclusion.json')['provenance'],items=len(rows),
        train_families=len({r['family_id'] for r in tq}),test_families=len({r['family_id'] for r in eq}),
        aligned_input_rows=len(tq),training_rows=[f['n'] for f in fits],valid=sum(r['format_ok'] for r in rows),
        disagree=sum(r['format_ok'] and r['reference']!=r['hue'] for r in rows),primary=main,overall=overall,language=perlang,
        opposite_answer=dict(peer),parents=[read(TRAIN/'closeout.json')['run'],read(TEST/'closeout.json')['run']],
        behavior_gates=[read(TRAIN/'conclusion.json')['discovery_behavior_gate'],read(TEST/'conclusion.json')['discovery_gate']],
        new_forwards=0,interventions=0)
    save(OUT/'conclusion.json',result);save(OUT/'disagreements.json',fams);write_lines(OUT/'case_results.jsonl',rows)
    save(OUT/'validation.json',dict(provenance=result['provenance'],sealed_predictions_sha256=ph,svd_max_error=err,
        checked_input_pairs=(len(eq)+len(tq))//2,disjoint_families=True,matching_templates=4,native_shards=sum(len(read(d/'native.json')['files']) for d in (TRAIN,TEST))))
    log('4/4 已保存逐题、分歧、双语和基线。'+str(main))
