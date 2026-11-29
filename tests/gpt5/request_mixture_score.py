"""Train one convex probability mixture on 53 leave-one-out full vocabularies."""
import hashlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp,softmax
from tokenizers import Tokenizer
from full_request_mixture_material import D, TRAIN, TRANSFER, read, save, file_sha, lines
from full_request_shift import MODEL, write_lines
from full_request_shift_score import by_word, centered, now
from lexicon_specificity_material import decode

LABELS=('mixture','constant','shift','wrong_mixture')
def interpolate(c,s,w):return (1-w)*c+w*s
def hash_row(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
def divergence(y,q):return float(np.sum(y*(np.log(y)-np.log(q))))

def fit():
    if (D/'weight.json').exists():return
    ids=read(D/'material-preview.json')['arm_cases']['fit'];families=sorted(ids['word']);archive=by_word(TRAIN)
    word=np.stack([centered(archive[ids['word'][f]]) for f in families]);color=np.stack([centered(archive[ids['color'][f]]) for f in families])
    target=softmax(color,axis=1);delta=color-word
    priors=np.empty_like(word);shifts=np.empty_like(word);bounds=[]
    for j,k in enumerate(families):
        other=np.arange(len(families))!=j
        priors[j]=target[other].mean(0);shifts[j]=softmax(word[j]+delta[other].mean(0))
        bounds.append(dict(id=k,fit_count=int(other.sum()),own_color=ids['color'][k],own_word=ids['word'][k],
             prior_sha=hash_row(priors[j]),shift_sha=hash_row(shifts[j])))
    assert len(families)==53 and min(priors.min(),shifts.min(),target.min())>0
    direction=shifts-priors
    def derivative(w):return float(-np.sum(target*direction/interpolate(priors,shifts,w))/len(families))
    d0,d1=derivative(0.),derivative(1.)
    weight=0. if d0>=0. else 1. if d1<=0. else brentq(derivative,0.,1.,xtol=1e-12)
    for j,r in enumerate(bounds):
        r['loss']={name:divergence(target[j],p) for name,p in [('constant',priors[j]),('shift',shifts[j]),('mixture',interpolate(priors[j],shifts[j],weight))]}
    write_lines(D/'folds.jsonl',bounds)
    save(D/'weight.json',dict(value=weight,derivative=[d0,derivative(weight),d1],folds=file_sha(D/'folds.jsonl'),utc=now(),
         mean_loss={k:float(np.mean([r['loss'][k] for r in bounds])) for k in ('constant','shift','mixture')},families=families,
         before_current_held_scoring=True,optimizer='convex derivative endpoints or brentq xtol=1e-12'))
    print('Fitted 53 leave-one-out folds, sealed lambda',weight,flush=True)

def forecast():
    if (D/'forecast-seal.json').is_file():
        assert read(D/'forecast-seal.json')['sha256']==file_sha(D/'forecast.npz');return
    ls=read(D/'weight.json');w=ls['value']
    old=read(TRANSFER/'forecast-seal.json');assert old['sha256']==file_sha(TRANSFER/'forecast.npz')
    with np.load(TRANSFER/'fit.npz') as f:c=np.exp(f['constant'])
    with np.load(TRANSFER/'forecast.npz') as f:ids=f['ids'].tolist();shift=f['logp']
    assert all(hash_row(v)==old['per_family'][k] for k,v in zip(ids,shift))
    predictions=interpolate(c[None,:],np.exp(shift),w)
    assert np.isfinite(predictions).all() and np.max(abs(predictions.sum(1)-1))<1e-10
    np.savez_compressed(D/'forecast.npz',ids=ids,probability=predictions)
    save(D/'forecast-seal.json',dict(utc=now(),sha256=file_sha(D/'forecast.npz'),per_family={k:hash_row(v) for k,v in zip(ids,predictions)},
         weight=file_sha(D/'weight.json'),parent_forecast=old['sha256'],n=predictions.size))
    print('Sealed',len(ids),'pre-scoring predictions; historical exposure retained.',flush=True)

def score():
    cs=read(D/'forecast-seal.json');assert cs['sha256']==file_sha(D/'forecast.npz') and cs['weight']==file_sha(D/'weight.json')
    w=read(D/'weight.json')['value'];pcon=read(TRANSFER/'conclusion.json')
    assert pcon['technical'] and pcon['behaviour_gate'] and all(all(all(v.values()) for v in read(TRANSFER/a/'calibration.json')['anchors'].values()) for a in ('word','color'))
    rows=lines(TRANSFER/'case_results.jsonl');true_bits=by_word(TRANSFER/'color');qmap={(q['id'],q['arm']):q for q in rows if not q['anchor']}
    with np.load(TRANSFER/'fit.npz') as f:constant=np.exp(f['constant'])
    with np.load(TRANSFER/'forecast.npz') as f:ids=f['ids'].tolist();shift=np.exp(f['logp'])
    with np.load(D/'forecast.npz') as f:assert ids==f['ids'].tolist();mix=f['probability']
    pos={k:i for i,k in enumerate(ids)};pairs=read(TRANSFER/'material.json')['pairs'];peer=dict(pairs)|{b:a for a,b in pairs}
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'));scores={};error=0.;native={}
    for i,k in enumerate(ids):
        r=qmap[k,'color'];bits=true_bits[r['case_id']];z=decode(bits);actual=softmax(z);first=r['first']
        assert first==np.argmax(actual) and first==r['generated'][0] and hash_row(mix[i])==cs['per_family'][k]
        m={};wrong=pos[peer[k]]
        for name,q in zip(LABELS,(mix[i],constant,shift[i],mix[wrong])):
            top=int(q.argmax());m[name]=dict(kl=divergence(actual,q),top=top,text=tk.decode([top],skip_special_tokens=False),
                ties=np.flatnonzero(q==q[top]).tolist(),exact=bool(top==first),rank=int(1+sum(q>q[first])),p_first=float(q[first]),
                p_top=float(q[top]),native_p_top=float(actual[top]))
        for old,val in [('constant',m['constant']),('shift',m['shift'])]:
            assert r['models'][old]['top']==val['top'];error=max(error,abs(r['models'][old]['kl']-val['kl']))
        error=max(error,abs(divergence(actual,shift[wrong])-r['models']['wrong']['kl']))
        stop=m['shift']['top']
        extra=dict(severe=(not m['shift']['exact'] and m['shift']['p_top']>=.5 and m['shift']['native_p_top']<=.01),
             p_shift_top_after=float(mix[i,stop]),kl_gain_vs_shift=m['shift']['kl']-m['mixture']['kl'],
             kl_gain_vs_constant=m['constant']['kl']-m['mixture']['kl'])
        scores[k]=dict(models=m,diagnostic=extra,peer=peer[k])
        for arm in ('word','color'):qmap[k,arm]['calibrated']=scores[k]
        native[k]=dict(case=r['case_id'],first_id=first,first_logit=float(z[first]),first_bf16=int(bits[first]),
            first_p=float(actual[first]),shift_id=stop,shift_logit=float(z[stop]),mixture_id=m['mixture']['top'],
            mixture_id_logit=float(z[m['mixture']['top']]))
    assert error<1e-9
    save(D/'native-checkpoints.json',native);save(D/'scores.json',scores);write_lines(D/'case_results.jsonl',rows)
    def paired(vals):return np.array([(vals[a]+vals[b])/2 for a,b in pairs])
    boot=np.random.default_rng(3269).integers(0,len(pairs),(30000,len(pairs)))
    stats={};contrasts={};pair_rows=[dict(a=a,b=b,names=[qmap[a,'color']['noun'],qmap[b,'color']['noun']],gain={}) for a,b in pairs]
    for name in LABELS:
        obs=paired({k:s['models'][name]['kl'] for k,s in scores.items()})
        ci=np.quantile(obs[boot].mean(1),[.025,.975])
        stats[name]=dict(kl=float(obs.mean()),ci=ci.tolist(),top1=sum(int(s['models'][name]['exact']) for s in scores.values()))
        if name!='mixture':
            g=paired({k:s['models'][name]['kl']-s['models']['mixture']['kl'] for k,s in scores.items()})
            lo,hi=np.quantile(g[boot].mean(1),[.025/3,1-.025/3])
            contrasts[name]=dict(mean=float(g.mean()),low=float(lo),high=float(hi),positive=int((g>0).sum()),passed=bool(g.mean()>=.1 and lo>0))
            for row,x in zip(pair_rows,g):row['gain'][name]=float(x)
    write_lines(D/'paired-results.jsonl',pair_rows)
    passed=all(x['passed'] for x in contrasts.values());severe=[k for k,s in scores.items() if s['diagnostic']['severe']]
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],weight=w,models=stats,gains=contrasts,passed=passed,
         adequate=bool(passed and stats['mixture']['ci'][1]<=.50 and stats['mixture']['top1']>=.75*len(ids)),fit=53,held=len(ids),pairs=len(pairs),
         severe=severe,original_behaviour=pcon['behaviour'],original_gate=True,endpoint_error=error,new_forwards=0,rows=len(rows),
         top_changes={n:dict(recovered=sum(s['models']['mixture']['exact'] and not s['models'][n]['exact'] for s in scores.values()),
         lost=sum(s['models'][n]['exact'] and not s['models']['mixture']['exact'] for s in scores.values())) for n in LABELS[1:]},utc=now()))
    print('Completed all 42 objects and all planned comparisons.',contrasts,flush=True)
