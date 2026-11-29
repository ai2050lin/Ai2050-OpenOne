"""Cross-fitted, cross-frame typical-colour predictions at the four frozen positions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from collections import Counter
from datetime import datetime
import numpy as np

from unaided_position_transfer import OUT, PARENT, AUDIT, SCORE, read, save, file_sha
from unaided_request_pilot import COLORS, lines, write_lines
from unaided_colour_score import floatbits, grams

ARMS=('color','shape')
FIELDS=('before20','write20','after20','after39')
BASES=('prior','category','spelling','static_mean','static_last')

def log(message):
    line=f'{datetime.now().isoformat(timespec="seconds")} {message}'
    print(line,flush=True)
    with (OUT/'output.log').open('a',encoding='utf8') as fp:fp.write(line+'\n')

def load_native(q):
    meta=read(PARENT/'native.json')
    names=sorted({r['noun'] for r in q})
    ix={(r['frame'],r['attribute'],r['noun']):i for i,r in enumerate(q)}
    order=np.array([[[ix[f,a,n] for n in names] for a in ARMS] for f in (0,1)])
    assert len(ix)==len(q)==80 and len(names)==len({r['family_id'] for r in q})==20
    ids=[];blocks={k:[] for k in ['embed','span_mean',*FIELDS]}
    for name,sha in meta['files'].items():
        assert file_sha(PARENT/name)==sha
        with np.load(PARENT/name,allow_pickle=False) as z:
            ids+=z['ids'].tolist()
            for k in blocks:blocks[k].append(z[k].copy() if k=='span_mean' else floatbits(z[k]))
    assert ids==[r['case_id'] for r in q]
    x={k:np.concatenate(v)[order] for k,v in blocks.items()}
    for k in FIELDS:
        assert np.array_equal(x[k][:,0,:,0],x[k][:,1,:,0])
    for f in range(2):
        for ri,si in zip(*order[f]):
            r,s=q[ri],q[si];t=r['sites'][0]+1
            assert r['input_ids'][:t]==s['input_ids'][:t] and r['sites']==s['sites']
            assert r['expected']==s['expected'] and r['family_id']==s['family_id']
    return names,order,x

def operator(x,f):
    """Weights of the 19 training labels for each test prediction, with zero diagonal."""
    train=x[1-f,0].astype('d')
    test=x[f].astype('d')
    n=len(train);H=np.zeros((2,n,n))
    gram=train@train.T;cross=test@train.T
    for i in range(n):
        idx=np.flatnonzero(np.arange(n)!=i)
        g=gram[np.ix_(idx,idx)];m=g.mean(0);grand=g.mean()
        k=g-m[:,None]-m+grand
        scales=np.sqrt(np.maximum(k.diagonal(),0)).clip(1.e-10)
        unit=k/scales[:,None]/scales
        c=cross[:,i,idx];cm=c.mean(1)
        cn=np.sqrt(np.maximum((test[:,i]**2).sum(1)-2*cm+grand,0)).clip(1.e-10)
        kc=(c-cm[:,None]-m+grand)/cn[:,None]/scales
        z=np.linalg.solve(unit+np.eye(n-1),kc.T).T
        H[:,i,idx]=z-z.mean(1)[:,None]+1/(n-1)
    return H

def direct(x,f,labels):
    """Independent direct feature implementation for checking the primary readout."""
    n=len(labels);pred=np.empty((2,n,labels.shape[1]))
    for i in range(n):
        keep=np.arange(n)!=i;a=x[1-f,0,keep].astype('d');b=x[f,:,i].astype('d')
        center=a.mean(0);a-=center;b-=center
        a/=np.linalg.norm(a,axis=-1,keepdims=True).clip(1.e-10)
        b/=np.linalg.norm(b,axis=-1,keepdims=True).clip(1.e-10)
        u,s,vh=np.linalg.svd(a,full_matrices=False);y=labels[keep];prior=y.mean(0)
        pred[:,i]=((b@vh.T)*(s/(s*s+1)))@u.T@(y-prior)+prior
    return pred

def simple(names,cat,native):
    n=len(names);H={};tri=[grams(s) for s in names]
    for k in BASES[:3]:
        w=np.zeros((n,n))
        for i in range(n):
            idx=[j for j in range(n) if j!=i]
            if k=='category':idx=[j for j in idx if cat[j]==cat[i]] or idx
            if k=='spelling':idx=sorted(idx,key=lambda j:(-len(tri[i]&tri[j])/len(tri[i]|tri[j]),names[j]))[:5]
            w[i,idx]=1/len(idx)
        H[k]=np.tile(w,(2,2,1,1))
    for k,x in [('static_mean',native['span_mean']),('static_last',native['embed'][:,:,:,0])]:
        H[k]=np.stack([operator(x,f) for f in range(2)])
    return H

def analyse():
    reg=read(OUT/'registration.json')
    assert reg['state']=='running' and read(OUT/'protocol.json')['analysis']['selection']['score']==file_sha(SCORE)
    log('核对原生轨迹、题号、物名和问题配对。')
    q=lines(OUT/'questions.jsonl');names,order,x=load_native(q);n=len(names)
    refs=[q[i]['expected'] for i in order[0,0]]
    for f in (0,1):
        assert [q[i]['expected'] for i in order[f,0]]==refs
    labels=np.array([COLORS.index(v) for v in refs]);Y=np.eye(len(COLORS))[labels]
    ops=simple(names,[q[i]['category'] for i in order[0,0]],x)
    raw_checks=[];random_rng=np.random.default_rng(3198)
    signs=random_rng.choice([-1,1],size=(16,n,x['after39'].shape[-1])).astype('f')
    for field in FIELDS:
        for p in range(4):
            z=x[field][:,:,:,p,:];key=f'{field}/{p}'
            ops[key]=np.stack([operator(z,f) for f in range(2)])
            if field=='after39':
                for f in range(2):
                    raw_checks.append(float(np.max(np.abs(ops[key][f]@Y-direct(z,f,Y)))))
                controls=[]
                for sign in signs:
                    matched=z*sign
                    assert np.array_equal(matched*matched,z*z)
                    controls.append(np.stack([operator(matched,f) for f in range(2)]))
                ops[f'random/{p}']=np.mean(controls,axis=0)
        log('已完成 '+field+' 的四个读出位置。')
    assert max(raw_checks)<1.e-7
    for f in (0,1):assert np.array_equal(ops['after39/0'][f,0],ops['after39/0'][f,1])
    assert all(np.max(np.abs(v.sum(-1)-1))<1.e-9 and np.all(v.diagonal(axis1=-2,axis2=-1)==0) for v in ops.values())
    # Each predicted score is H times all family labels. Refit every permuted training label
    # and evaluate its permuted held-family target via the pairwise equal-label indicator.
    all_labels=[labels];rng=np.random.default_rng(193198)
    all_labels+= [rng.permutation(labels) for _ in range(1999)]
    all_labels=np.asarray(all_labels)
    eq=(all_labels[:,:,None]==all_labels[:,None,:]).reshape(len(all_labels),-1).astype('d')
    k=len(COLORS)
    def margins(w):
        return ((k/n)*(eq@w.reshape(-1))-1)/(k-1)
    tests=[]
    for p in (1,2,3):
        deltas=[]
        for f in range(2):
            main=margins(ops[f'after39/{p}'][f,0])
            controls=[ops[f'after39/{p}'][f,1],ops['after39/0'][f,0],
                      ops[f'random/{p}'][f,0],*[ops[b][f,0] for b in BASES]]
            deltas.extend(main-margins(w) for w in controls)
        tests.append(np.min(deltas,axis=0))
    statistics=np.array(tests);null=statistics[:,1:].max(0)
    adjusted=(1+(null[:,None]>=statistics[:,0]).sum(0))/len(all_labels)
    passed=(statistics[:,0]>0)&(adjusted<=.05)
    scores={key:w@Y for key,w in ops.items()}
    def metric(sc):
        selected=sc[np.arange(n),labels];top=sc.argmax(-1)
        return dict(hits=int(sum(top==labels)),ties=int(sum((sc==sc.max(-1,keepdims=True)).sum(-1)>1)),
                    mean_margin=float(((k*selected-sc.sum(-1))/(k-1)).mean()))
    cells={key:[[metric(sc[f,a]) for a in range(2)] for f in range(2)] for key,sc in scores.items()}
    old={r['case_id']:r for r in lines(AUDIT/'case_results.jsonl')}
    provenance=read(PARENT/'conclusion.json')['provenance']|dict(seed=3198)
    rows=[]
    for f in range(2):
        for a,arm in enumerate(ARMS):
            for i,idx in enumerate(order[f,a]):
                orig=q[idx];record=old[orig['case_id']];assert record['noun']==names[i]
                by={key:sc[f,a,i].tolist() for key,sc in scores.items()}
                rows.append(dict(case_id=orig['case_id'],noun=names[i],family=orig['family_id'],frame=f,attribute=arm,
                    prompt=orig['prompt'],reference=refs[i],training_class_count=refs.count(refs[i])-1,
                    positions=orig['sites'],token_ids=[orig['input_ids'][v] for v in orig['sites']],scores=by,
                    raw=record['budget']['32']['raw'],eos=record['budget']['32']['eos'],provenance=provenance))
    write_lines(OUT/'case_results.jsonl',rows)
    np.savez_compressed(OUT/'linear-operators.npz',**{key.replace('/','_'):w for key,w in ops.items()},
                        labels=labels,permutation_primary=statistics,names=np.asarray(names))
    result=dict(run=reg['id'],parent=read(OUT/'history.json')['parent'],provenance=provenance,
        classes=list(COLORS),families=n,questions=len(rows),counts=dict(Counter(refs)),statistics=statistics[:,0].tolist(),
        p_adjusted=adjusted.tolist(),passes=passed.tolist(),cells=cells,max_direct_error=max(raw_checks),
        causal_interventions=0,independent_confirmation=False)
    save(OUT/'conclusion.json',result)
    log('完成 1999 次整家族标签置换和独立矩阵复算。统计量 '+str(result['statistics'])+'，校正 p '+str(result['p_adjusted']))

if __name__=='__main__':analyse()
