"""Full-vocabulary training, held forecasts and preregistered paired scoring."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import re
import numpy as np
from scipy.special import logsumexp
from tokenizers import Tokenizer
from full_request_shift import D, TRAIN, MODEL, read, save, file_sha, lines, write_lines
from lexicon_specificity_material import decode

ARMS=('word','color')
MODELS=('shift','unshifted','constant','wrong')
BASIC=set('black blue brown gray grey green orange pink purple red white yellow'.split())
def now():return datetime.now(timezone.utc).isoformat()
def by_word(folder):
    vals={}
    for f,h in read(folder/'vocab.json')['files'].items():
        assert file_sha(folder/f)==h
        with np.load(folder/f) as z:
            for key,bits in zip(z['ids'].tolist(),z['bf16']):
                assert key not in vals and bits.shape==(151936,) and bits.dtype==np.uint16
                vals[key]=bits
    return vals

def centered(bits):
    x=decode(bits).astype('float64')
    return x-x.mean()

def logp(x):return x-logsumexp(x,axis=-1,keepdims=True)

def fit():
    dest=D/'fit.npz'
    if (D/'fit-seal.json').is_file():
        assert file_sha(dest)==read(D/'fit-seal.json')['sha256'];return
    vals=by_word(TRAIN)
    qs=lines(TRAIN/'questions.jsonl')
    idx={(q['id'],q['condition']):q['case_id'] for q in qs if q['condition'] in ARMS}
    keys=sorted({k for k,arm in idx});assert len(keys)==53 and not set(keys)&set(read(D/'material.json')['held'])
    shift=np.zeros(151936);mixture=np.zeros_like(shift)
    for k in keys:
        z,c=(centered(vals[idx[k,a]]) for a in ARMS)
        shift+=c-z;mixture+=np.exp(logp(c))
    shift/=len(keys);constant=np.log(mixture/len(keys))
    assert np.isfinite(constant).all() and abs(logsumexp(constant))<1e-10 and abs(shift.mean())<1e-10
    np.savez_compressed(dest,shift=shift,constant=constant,ids=keys)
    save(D/'fit-seal.json',dict(sha256=file_sha(dest),utc=now(),train=keys,dimensions=shift.size,
        discovery_vocab=file_sha(TRAIN/'vocab.json'),status='before held word acquisition'))

def validate_arm(arm):
    folder=D/arm;qs=[q for q in lines(D/'questions.jsonl') if q['arm']==arm]
    vals=by_word(folder);ans={r['case_id']:r for r in lines(folder/'native-answers.jsonl')}
    assert set(vals)==set(ans)=={q['case_id'] for q in qs} and len(vals)==44 and read(folder/'native.json')['exact']
    train=by_word(TRAIN);old={r['case_id']:r for r in lines(TRAIN/'native-answers.jsonl')}
    eos=set(read(folder/'native.json')['eos']);t=Tokenizer.from_file(str(MODEL/'tokenizer.json'));anchors={}
    for q in qs:
        k=q['case_id'];r=ans[k];seq=r['generated_ids'];ended=seq[-1] in eos;b=vals[k]
        assert ended==r['eos'] and t.decode(seq[:-1] if ended else seq,skip_special_tokens=False)==r['output']
        assert np.argmax(decode(b))==seq[0]==r['first_id']
        if q['anchor']:
            anchors[k]=dict(bits=np.array_equal(b,train[k]),tokens=(seq==old[k]['generated_ids']),output=r['output']==old[k]['output'])
    assert len(anchors)==2 and all(all(v.values()) for v in anchors.values())
    save(folder/'calibration.json',dict(anchors=anchors,questions=len(qs),eos=sorted(eos)))
    return qs,vals,ans

def forecast():
    keys=read(D/'material.json')['held'];dest=D/'forecast.npz'
    if (D/'forecast-seal.json').is_file():
        assert read(D/'forecast-seal.json')['sha256']==file_sha(dest);return
    assert not (D/'color'/'native.json').exists()
    qs,vals,_=validate_arm('word');ix={q['id']:q['case_id'] for q in qs if not q['anchor']}
    with np.load(D/'fit.npz') as z:shift=z['shift']
    lp=np.stack([logp(centered(vals[ix[k]])+shift) for k in keys])
    assert lp.shape==(42,151936)
    np.savez_compressed(dest,ids=keys,logp=lp)
    save(D/'forecast-seal.json',dict(utc=now(),sha256=file_sha(dest),fit=file_sha(D/'fit.npz'),
        word_vocab=file_sha(D/'word'/'vocab.json'),per_family={k:hashlib.sha256(row.tobytes()).hexdigest() for k,row in zip(keys,lp)},
        no_colour_capture=not (D/'color'/'vocab.json').exists(),scope='single next-token log probabilities, float64'))

def evaluate():
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    seal=read(D/'forecast-seal.json');assert seal['sha256']==file_sha(D/'forecast.npz') and seal['no_colour_capture']
    start=read(D/'color'/'opened.json');assert start['forecast']==seal['sha256'] and start['utc']>=seal['utc']
    qa={};vocab={};answers={}
    for arm in ARMS:qa[arm],vocab[arm],answers[arm]=validate_arm(arm)
    with np.load(D/'forecast.npz') as z:keys=z['ids'].tolist();pred=z['logp']
    with np.load(D/'fit.npz') as z:shift=z['shift'];constant=z['constant']
    index={k:j for j,k in enumerate(keys)};pairs=read(D/'material.json')['pairs'];peer=dict(pairs)|{b:a for a,b in pairs}
    inv=set(read(TRAIN/'seal.json')['colour_words'])
    rows=[];results={}
    for arm in ARMS:
        for q in qa[arm]:
            k=q['case_id'];r=answers[arm][k];out=r['output'].strip();lower=bool(r['eos'] and re.fullmatch('[a-z]+',out))
            rows.append(dict(q,output=r['output'],eos=r['eos'],generated=r['generated_ids'],first=r['first_id'],lower=lower,basic=lower and out in BASIC,
                human=lower and out.replace('grey','gray')==q['expected'],outside=lower and out not in inv,peer_id=peer.get(q['id'])))
    by={(r['arm'],r['id']):r for r in rows if not r['anchor']}
    for k in keys:
        w,c=by['word',k],by['color',k];lo=logp(centered(vocab['word'][w['case_id']]));truth=logp(centered(vocab['color'][c['case_id']]))
        p=np.exp(truth);y=c['first'];models=[pred[index[k]],lo,constant,pred[index[peer[k]]]]
        assert np.max(np.abs(models[0]-logp(lo+shift)))<1e-10 and abs(p.sum()-1)<1e-10
        rec={}
        for label,lp in zip(MODELS,models):
            top=int(lp.argmax());text=tk.decode([top],skip_special_tokens=False)
            rec[label]=dict(kl=float(p@(truth-lp)),top=top,text=text,exact=bool(top==y),
                tied_ids=np.flatnonzero(lp==lp[top]).tolist(),rank=int(1+(lp>lp[y]).sum()),logp_actual=float(lp[y]),
                literal_answer=bool(c['eos'] and text==c['output']))
        results[k]=rec;c['models']=rec;w['models']=rec
    write_lines(D/'case_results.jsonl',rows);save(D/'scores.json',results)
    rng=np.random.default_rng(3268);boot=rng.integers(0,len(pairs),(30000,len(pairs)))
    report={};gains={};pairrows=[]
    def paired(x):return np.array([(x[a]+x[b])/2 for a,b in pairs])
    for m in MODELS:
        kl=paired({k:results[k][m]['kl'] for k in keys});ci=np.quantile(kl[boot].mean(1),[.025,.975])
        report[m]=dict(kl=float(kl.mean()),ci=ci.tolist(),exact=sum(results[k][m]['exact'] for k in keys),
            whole=sum(results[k][m]['literal_answer'] for k in keys))
        if m!='shift':
            gain=paired({k:results[k][m]['kl']-results[k]['shift']['kl'] for k in keys})
            ci=np.quantile(gain[boot].mean(1),[.025/3,1-.025/3])
            gains[m]=dict(mean=float(gain.mean()),ci=ci.tolist(),positive=int(sum(gain>0)),passed=bool(gain.mean()>=.1 and ci[0]>0))
    for a,b in pairs:pairrows.append(dict(a=a,b=b,names=[by['color',k]['noun'] for k in (a,b)],gains={m:np.mean([results[k][m]['kl']-results[k]['shift']['kl'] for k in (a,b)]) for m in MODELS[1:]}))
    write_lines(D/'paired-results.jsonl',pairrows);beh={}
    for arm in ARMS:
        panel=[q for q in rows if q['arm']==arm and not q['anchor']]
        beh[arm]={m:sum(q[m] for q in panel) for m in ('eos','lower','basic','human','outside')}
    ok=all(beh[a]['lower']/42>=.85 for a in ARMS) and beh['word']['outside']/42>=.75 and beh['color']['basic']/42>=.85 and beh['color']['human']/42>=.65
    relative=ok and all(r['passed'] for r in gains.values())
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],families=len(keys),pairs=len(pairs),training=53,rows=len(rows),behaviour=beh,
        behaviour_gate=ok,technical=True,models=report,gains=gains,relative=relative,adequate=bool(relative and report['shift']['ci'][1]<=.50 and report['shift']['exact']/42>=.75)))
    print(read(D/'conclusion.json'),flush=True)
