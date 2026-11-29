"""Cross-fitted cross-answer-language ridge readouts on the original BF16 records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from collections import Counter
from datetime import datetime
from itertools import product
import numpy as np

from unaided_language_transfer import PARENT,OUT,read,save,file_sha,lines,write_lines,ENTRY
from unaided_position_score import operator,direct
from unaided_colour_score import floatbits,grams
from real_object_color_material import COLORS

LANG=('English','Chinese')
CELLS=list(product(range(2),repeat=3))
FIELDS=('before20','write20','after20','after39')
BASES=('prior','category','spelling','static_mean','static_last')

def log(s):
    msg=datetime.now().isoformat(timespec='seconds')+' '+s;print(msg,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as f:f.write(msg+'\n')

def load():
    qs=lines(OUT/'questions.jsonl');rs=lines(PARENT/'case_results.jsonl')
    names=sorted({q['noun'] for q in qs});n=len(names)
    assert n==len({q['family_id'] for q in qs})==53
    ix={(q['frame'],LANG.index(q['ask']),LANG.index(q['language']),q['noun']):i for i,q in enumerate(qs)}
    order=np.array([[[[ix[f,a,b,k] for k in names] for b in range(2)] for a in range(2)] for f in range(2)])
    assert len(ix)==len(qs)==len(rs)==8*n and all(q['case_id']==r['case_id'] for q,r in zip(qs,rs))
    meta=read(PARENT/'native.json');stored={k:[] for k in ('span_mean','embed',*FIELDS)};ids=[]
    for fn,h in meta['files'].items():
        assert file_sha(PARENT/fn)==h
        with np.load(PARENT/fn,allow_pickle=False) as z:
            ids+=z['ids'].tolist()
            for k in stored:stored[k].append(z[k].copy() if k=='span_mean' else floatbits(z[k]))
    assert ids==[q['case_id'] for q in qs]
    x={k:np.concatenate(v)[order] for k,v in stored.items()}
    for f,a in product(range(2),repeat=2):
        for i,j in zip(order[f,a,0],order[f,a,1],strict=True):
            q,r=qs[i],qs[j]
            assert q['sites']==r['sites'] and q['family_id']==r['family_id'] and q['expected']==r['expected']
            assert [t for t,(u,v) in enumerate(zip(q['input_ids'],r['input_ids'],strict=True)) if u!=v]==[q['sites'][2]]
        for k in FIELDS:assert np.array_equal(x[k][f,a,0,:,:2],x[k][f,a,1,:,:2])
    return qs,rs,names,order,x

def operators(x,same=False,check=None,labels=None):
    n=x.shape[3];h=np.empty((2,2,2,n,n))
    for f,a,b in CELLS:
        train=x[1-f,a,b if same else 1-b];test=x[f,a,b]
        pair=np.stack([np.stack([train,train]),np.stack([test,test])])
        h[f,a,b]=operator(pair,1)[0]
        if check is not None:
            independent=direct(pair,1,labels)[0]
            check.append(float(np.max(abs(h[f,a,b]@labels-independent))))
    assert np.all(np.diagonal(h,axis1=-2,axis2=-1)==0) and np.allclose(h.sum(-1),1,rtol=0,atol=1e-9)
    return h

def simple(names,categories,x):
    n=len(names);base={}
    tri=[grams(k) for k in names]
    for k in BASES[:3]:
        H=np.zeros((n,n))
        for i in range(n):
            idx=[j for j in range(n) if i!=j]
            if k=='category':idx=[j for j in idx if categories[i]==categories[j]] or idx
            if k=='spelling':idx=sorted(idx,key=lambda j:(-len(tri[i]&tri[j])/len(tri[i]|tri[j]),names[j]))[:5]
            H[i,idx]=1/len(idx)
        base[k]=np.broadcast_to(H,(2,2,2,n,n))
    base['static_mean']=operators(x['span_mean'])
    base['static_last']=operators(x['embed'][:,:,:,:,0])
    return base

def analyse():
    assert read(OUT/'registration.json')['state']=='running'
    selection=read(OUT/'protocol.json')['analysis']['selection']
    for name,h in selection['dependencies'].items():assert file_sha(ENTRY.with_name(name))==h
    assert file_sha(OUT/'material.json')==selection['material']
    log('1/5 核对 53 份原场及语言指令之前的配对 token。')
    qs,rs,names,order,x=load();n=len(names);K=len(COLORS)
    ref=[qs[i]['expected'] for i in order[0,0,0]]
    y=np.array([COLORS.index(v) for v in ref]);Y=np.eye(K)[y]
    h=simple(names,[qs[i]['category'] for i in order[0,0,0]],x);checks=[]
    for field in FIELDS:
        for p in range(4):
            h[f'{field}/{p}']=operators(x[field][:,:,:,:,p],check=checks if (field,p)==('after39',3) else None,labels=Y)
        log('2/5 已拟合四位置 '+field+'。')
    for p in range(4):
        h[f'same/{p}']=operators(x['after39'][:,:,:,:,p],same=True)
        if p<2:
            assert np.array_equal(h[f'same/{p}'],h[f'after39/{p}'])
            assert np.array_equal(h[f'after39/{p}'][:,:,0],h[f'after39/{p}'][:,:,1])
    assert len(checks)==8 and max(checks)<1e-7
    log('3/5 整个物名家族置换，重算标签与参照色领先分。')
    rng=np.random.default_rng(3203);shuffled=np.stack([y]+[rng.permutation(y) for _ in range(3999)])
    eq=(shuffled[:,:,None]==shuffled[:,None,:]).reshape(4000,-1).astype('d')
    def advantage(delta):
        return (K/(n*(K-1)))*(eq@delta.reshape(-1))
    minimum=[]
    for p in (1,2,3):
        diffs=[advantage((h[f'after39/{p}'][:,:,b]-h[other][:,:,b]).mean((0,1)))
               for b in range(2) for other in ('after39/0',*BASES)]
        minimum.append(np.min(diffs,axis=0))
    minimum=np.array(minimum);null=minimum[:,1:].max(0)
    probs=(1+(null[:,None]>=minimum[:,0]-1e-14).sum(0))/4000
    tests=[dict(position=p,min_gain=minimum[p-1,0],p_adj=probs[p-1],passed=bool(minimum[p-1,0]>=.02 and probs[p-1]<=.05)) for p in (1,2,3)]
    log('4/5 核对冻结读出和原模型实际作答，保留各类不一致。')
    scores={k:v@Y for k,v in h.items()};cells={};rawrows={};wrong=Counter()
    dirs={};same_hits={};mismatches=[]
    train_support=Counter(ref)
    for field,z in scores.items():
        cells[field]=[]
        for f,a,b in CELLS:
            sv=z[f,a,b];top=sv.argmax(-1)
            chosen=sv[np.arange(n),y];m=(K*chosen-sv.sum(1))/(K-1)
            hits=int((top==y).sum())
            shuffled_noun=(np.sum(np.bincount(top,minlength=K)*np.bincount(y,minlength=K))-hits)/(n*(n-1))
            cells[field].append(dict(frame=f,ask=LANG[a],answer=LANG[b],hits=hits,n=n,
                ties=int(((sv==sv.max(-1,keepdims=True)).sum(-1)>1).sum()),margin=float(m.mean()),
                mismatched=float(shuffled_noun)))
            for i,j in enumerate(order[f,a,b]):
                q=qs[j];r=rs[j];cid=q['case_id']
                row=rawrows.setdefault(cid,dict(r,train_family_count=n-1,train_target_n=train_support[q['expected']]-1,decoder={}))
                row['decoder'][field]=dict(hue=COLORS[top[i]],margin=float(m[i]),scores=sv[i].tolist())
                if field=='after39/3' and r['format_ok'] and r['hue']!=r['reference']:
                    outcome='human' if top[i]==y[i] else 'answer' if COLORS[top[i]]==r['hue'] else 'neither'
                    wrong[outcome]+=1;row['when_model_wrong']=outcome
        dirs[field]=[dict(answer=LANG[b],hits=sum(c['hits'] for c in cells[field] if c['answer']==LANG[b]),n=4*n,
                 margin=np.mean([c['margin'] for c in cells[field] if c['answer']==LANG[b]])) for b in range(2)]
    rows=[rawrows[q['case_id']] for q in qs]
    prior=read(PARENT/'conclusion.json')
    valid=sum(r['format_ok'] for r in rs);totalwrong=valid-sum(r['hit'] for r in rs);assert sum(wrong.values())==totalwrong
    result=dict(run=read(OUT/'registration.json')['id'],parent=prior['run'],provenance=prior['provenance'],families=n,items=len(rows),tests=tests,
        reference_counts=dict(train_support),positions=read(PARENT/'native.json')['positions'],cells=cells,directions=dirs,
        wrong=dict(wrong),original_valid=valid,original_wrong=totalwrong,previous_behavior=prior['discovery_behavior_gate'],
        prediction_gate=any(t['passed'] for t in tests),independent_material_gate=False,new_acquisition=0,interventions=0)
    save(OUT/'conclusion.json',result);write_lines(OUT/'case_results.jsonl',rows)
    save(OUT/'validation.json',dict(provenance=prior['provenance'],checked_prefix_pairs=n*4,checked_sites_before_cue=2,
        native_shards=53,svd_max_error=max(checks),svd_scores_per_cell=n*K,svd_cells=8,permutations=3999))
    log('5/5 完成。'+str(tests)+str(wrong))
