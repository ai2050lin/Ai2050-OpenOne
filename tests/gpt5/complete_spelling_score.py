"""Decompose each word's sequence probability and score the two frozen transfer directions."""
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from complete_spelling_history import D,SPELL,REQUEST,read,save,file_sha
from unaided_colour_memory import lines,write_lines
from fine_request_score import residuals

def arrays(bits):
    return (bits.astype('uint32')<<16).view('float32').astype('float64')

def measure():
    cap=read(D/'capture.json');spec=read(D/'material.json');assert cap['passed']
    old={r['case_id']:r for r in lines(SPELL/'case_results.jsonl') if r['panel']!='survey'}
    for name,sha in cap['files'].items():
        assert file_sha(D/name)==sha
        with np.load(D/name) as z:
            for j,k in enumerate(z['ids'].tolist()):
                one=arrays(z['first'][j]);two=arrays(z['second'][j])
                norm=float(logsumexp(one));norm2=logsumexp(two,axis=1)
                scores={};conditional=[]
                for form,seqs in spec['sequences'].items():
                    raw=[float(one[s[0]]-norm) for s in seqs]
                    scores[form]=raw.copy()
                    if form=='title':
                        scores['first']=raw.copy();scores['wrong']=raw.copy()
                        for i,wi in enumerate(spec['indices']):
                            a,b=seqs[wi];assert a==z['starts'][i]
                            correct=float(two[i,b]-norm2[i]);wrong=float(two[i,spec['wrong'][i]]-norm2[i])
                            scores['title'][wi]+=correct;scores['wrong'][wi]+=wrong
                            conditional.append(dict(word=spec['words'][wi],first_id=a,second_id=b,wrong_id=spec['wrong'][i],first_logit=float(one[a]),first_logp=raw[wi],next_logit=float(two[i,b]),wrong_logit=float(two[i,spec['wrong'][i]]),next_logz=float(norm2[i]),next_logp=correct,wrong_logp=wrong,top=int(two[i].argmax())))
                old[k].update(scores=scores,conditional=conditional,first_logz=norm,full_field=cap['index'][k])
    for r in old.values():
        r.pop('values',None)
        if 'scores' not in r:r.update(scores=None,conditional=None,full_field=None,first_logz=None)
    write_lines(D/'case_results.jsonl',old.values())
    return list(old.values())

def score():
    if not read(D/'capture.json')['passed']:
        save(D/'conclusion.json',dict(status='stopped_calibration',cause='自然首片后的真实第二词与原档未全部一致。'));return
    rows=measure();s=read(D/'material.json');eligible=read(REQUEST/'matches.json')
    test=sorted(k for k,v in eligible.items() if v['eligible'])
    ref={r['id']:r for r in rows if r['panel']=='reference'}
    target={a:{r['id']:r for r in rows if r['panel']=='request' and r['scores'] and r['attribute']==a} for a in ('color','shape')}
    fit=sorted(k for k,r in ref.items() if r['stage']=='fit')
    donor={k:eligible[k]['donor'] for k in test}
    assert len(fit)==53 and len(test)==47 and all(donor[k] in fit and ref[donor[k]]['expected']==ref[k]['expected'] for k in test)
    def vector(data,f):
        return residuals({k:dict(expected=r['expected'],measured=dict(fine=r['scores'][f],group=r['basic_groups'])) for k,r in data.items()},fit)[0]
    forms=('lower','title','first','wrong')
    source=[]
    for f in forms:
        v=vector(ref,f)
        for k in test:
            other=donor[k];source.append(dict(identity=k,form=f,source=ref[k]['case_id'],other=ref[other]['case_id'],own=v[k].tolist(),wrong=v[other].tolist()))
    write_lines(D/'forecasts.jsonl',source);save(D/'forecast-seal.json',dict(source=file_sha(D/'forecasts.jsonl'),discovery=fit,held=test,donors=donor))
    preds={(r['identity'],r['form']):r for r in lines(D/'forecasts.jsonl')}
    n=len(test);rng=np.random.default_rng(3262);bootstrap=rng.integers(n,size=(30000,n))
    hue=np.array([ref[k]['expected'] for k in test]);perm=np.tile(np.arange(n),(3999,1))
    for h in sorted(set(hue)):
        ii=np.flatnonzero(hue==h);perm[:,ii]=np.stack([rng.permutation(ii) for _ in range(3999)])
    order=np.stack([rng.permutation(len(s['words'])) for _ in range(3999)])
    def stats(x):
        lo,hi=np.quantile(x[bootstrap].mean(1),[.025/8,1-.025/8])
        return dict(mean=float(np.mean(x)),lo=float(lo),hi=float(hi),positive=int(np.count_nonzero(x>0)))
    vals={};report={};family=[];effects={}
    for f in forms:
        for a,d in target.items():vals[f,a]=vector(d,f)
    for f,g in [('lower','lower'),('title','title'),('lower','title'),('title','lower'),('lower','first'),('first','lower'),('lower','wrong'),('wrong','lower')]:
        key=f+'-'+g; ps=[preds[k,f] for k in test]; own=np.array([p['own'] for p in ps]);wrong=np.array([p['wrong'] for p in ps])
        measured={};nulls={};words={}
        for a in target:
            tgt=np.array([vals[g,a][k] for k in test]);same=(tgt*own).sum(1);other=(tgt*wrong).sum(1)
            measured[a]=same-other;nulls[a]=((tgt@own.T)[np.arange(n)[None,:],perm]-other).mean(1)
            table=(own-wrong).T@tgt/n;words[a]=table[order,np.arange(len(s['words']))[None,:]].sum(1)
            for j,k in enumerate(test):
                family.append(dict(direction=key,identity=k,case=target[a][k]['case_id'],control=ref[donor[k]]['case_id'],source=ref[k]['case_id'],arm=a,own=float(same[j]),other=float(other[j]),advantage=float(measured[a][j])))
        for v in (measured,nulls,words):v['additional']=v['color']-v['shape']
        effects[key]=measured;report[key]={}
        for a,value in measured.items():
            st=stats(value);pi=(1+sum(nulls[a]>=st['mean']-1e-12))/4000;pw=(1+sum(words[a]>=st['mean']-1e-12))/4000
            report[key][a]=dict(st,p_identity=float(pi),p_words=float(pw),passed=bool(st['mean']>=.05 and st['lo']>0 and max(pi,pw)<=.00625))
    contrasts={}
    for main,other in [('lower-title','lower-first'),('lower-title','lower-wrong'),('title-lower','first-lower'),('title-lower','wrong-lower')]:
        contrasts[main+'/'+other]={a:stats(effects[main][a]-effects[other][a]) for a in ('color','shape','additional')}
    write_lines(D/'family-metrics.jsonl',family)
    save(D/'conclusion.json',dict(status='completed',groups=report,paired_control_changes=contrasts,eligible=n,hues=dict(Counter(hue.tolist())),words=s['words'],
            direct_pass=all(report[k][a]['passed'] for k in ('lower-title','title-lower') for a in ('shape','additional')),both_frames=False,
            complete_answers={p:{f:sum(bool(r['outcomes'][f]['exact']) for r in rows if r['scores'] and r['panel']==p) for f in ('lower','title')} for p in ('reference','request')}))
    print('Eligible',n,'directions',report['lower-title'],report['title-lower'],flush=True)
