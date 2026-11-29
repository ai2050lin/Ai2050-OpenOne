"""Test the frozen matched lexicons on family-disjoint noun pairs and retain each contribution."""
from collections import Counter
import hashlib
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from lexicon_specificity_history import D, PREVIOUS, TARGET, read, save, file_sha
from lexicon_specificity_material import decode, originals
from unaided_colour_memory import lines, write_lines

GROUPS=('fine','control1','control2','control3')


def centered(x):
    return x-x.mean(axis=-1,keepdims=True)


def standardized(x,fit):
    mean=x[fit].mean(axis=0)
    scale=x[fit].std(axis=0)
    assert np.all(scale>1.e-10)
    y=centered((x-mean)/scale)
    return y/np.maximum(1.e-12,np.linalg.norm(y,axis=1,keepdims=True)),dict(mean=mean.tolist(),sd=scale.tolist())


def run():
    pop=read(D/'population.json');lex=read(D/'lexicons.json');seal=read(D/'lexicon-seal.json')
    assert file_sha(D/'lexicons.json')==seal['lexicons'] and file_sha(D/'population.json')==seal['population']
    source={r['case_id']:r for r in lines(TARGET/'case_results.jsonl')}
    previous={r['case_id']:r for r in lines(PREVIOUS/'case_results.jsonl')}
    qs=lines(TARGET/'questions.jsonl')
    ids=sorted(pop['table']);fit=[i for i,k in enumerate(ids) if pop['table'][k]['fit']]
    keys=[q['case_id'] for q in qs if lex['passed'] or pop['table'][q['id']]['fit']]
    words=list(lex['features'])
    forms={'lower':np.array([lex['features'][w]['id'] for w in words]),
           'title':np.array([v[0] if len(v)==1 else -1 for w in words for v in [lex['features'][w]['upper']]])}
    raw={};rawfield={};ok=0
    for key,bits in originals(keys):
        row=source[key];x=decode(bits);norm=float(logsumexp(x))
        assert hashlib.sha256(bits.tobytes()).hexdigest()==row['vocab_sha'] and int(x.argmax())==row['first']==row['generated_ids'][0]
        assert abs(norm-row['first_logz'])<1.e-12
        raw[key]={f:[float(x[j]-norm) if j>=0 else None for j in ix] for f,ix in forms.items()}
        for i,w in enumerate(pop['words']):
            assert abs(raw[key]['lower'][words.index(w)]-row['scores']['lower'][i])<1.e-12
        rawfield[key]=bits[forms['lower']].copy()
        ok+=1
    np.savez_compressed(D/'raw-words.npz',cases=keys,words=words,bf16=np.stack([rawfield[k] for k in keys]))
    trans={q['id']:q['case_id'] for q in qs if q['panel']=='reference'}
    positions={k:i for i,k in enumerate(ids)}
    pairs=pop['pairs'];byid={};counts=Counter();stats={};fits={}
    for p in pairs:
        for j,k in enumerate(p):byid[k]=p[1-j]
    rng=np.random.default_rng(3265)
    boots=rng.integers(len(pairs),size=(30000,len(pairs))) if pairs else []
    def normed(k,arm,form,ws):
        key=trans[k] if arm=='ref' else pop['table'][k]['cases'][arm]
        return [raw[key][form][words.index(w)] for w in ws]
    details={k:{} for k in ids};pair_data={}
    for form in ('lower','title'):
        support=[i for i in lex['support'] if form=='lower' or len(lex['features'][pop['words'][i]]['upper'])==1]
        if len(support)<2 or not lex['passed']:
            stats[form]=dict(measured=False,support=support,reason='共同支持未达到词表材料门或没有足够完整单片词');continue
        matrices={};fits[form]={};gains={}
        for group in GROUPS:
            ws=[lex['groups'][group][i] for i in support]
            c,s,r=[np.array([normed(k,a,form,ws) for k in ids]) for a in ('color','shape','ref')]
            x,xfit=standardized(centered(c-s),fit);y,yfit=standardized(centered(r),fit)
            fits[form][group]=dict(words=ws,request=xfit,reference=yfit)
            matrices[group]=x@y.T
            gains[group]=[]
            for a,b in pairs:
                i,j=positions[a],positions[b]
                adv=[]
                for k,ii,jj in [(a,i,j),(b,j,i)]:
                    own=float(matrices[group][ii,ii]);wrong=float(matrices[group][ii,jj])
                    value=own-wrong;adv.append(value)
                    details[k].setdefault(form,{})[group]=dict(words=ws,delta=x[ii].tolist(),reference=y[ii].tolist(),other_ref=y[jj].tolist(),own=own,wrong=wrong,gain=value)
                gains[group].append(np.mean(adv))
        fine=np.array(gains['fine']);comparison={}
        for tag in GROUPS:
            dif=fine if tag=='fine' else fine-np.array(gains[tag])
            if not len(dif):continue
            ci=np.quantile(dif[boots].mean(axis=1),[.025/4,1-.025/4])
            nz=dif[np.abs(dif)>1.e-10];wins=int(np.sum(nz>0))
            p=binomtest(wins,len(nz),.5,alternative='greater').pvalue if len(nz) else 1.
            comparison[tag]=dict(mean=float(dif.mean()),lo=float(ci[0]),hi=float(ci[1]),wins=wins,nonzero=len(nz),sign_p=float(p),
                                 passes=bool(dif.mean()>=.05 and ci[0]>0 and p<=.05/4))
        for j,(a,b) in enumerate(pairs):
            pair_data.setdefault((a,b),{})[form]={g:float(gains[g][j]) for g in GROUPS}
        stats[form]=dict(measured=True,support=support,mean_gain={g:float(np.mean(h)) for g,h in gains.items()},contrasts=comparison)
    rst=[]
    for k,q in source.items():
        if not (q['panel']=='reference' and k in trans.values() or k in previous):
            continue
        subject=q['id'];meta=pop['table'][subject]
        anchor=source[trans[subject]]
        orig=previous.get(k)
        why=(orig['missing'] if orig and orig['frame'] else
             '原发现家族，仅参与拟合' if meta['fit'] else
             '旧资格或同类同位独立配对缺失' if subject not in byid else
             '词表匹配材料门未通过' if not lex['passed'] else None)
        rst.append(dict(case_id=k,id=subject,noun=q['noun'],family=meta['family'],panel=q['panel'],arm=q['attribute'],frame=q['frame'],
                        prompt=q['prompt'],input_ids=q['input_ids'],generated=q['generated_ids'],output=q['output'],eos=q['eos'],
                        sites=orig['sites'] if orig else [len(q['input_ids'])-1],human_reference=q['expected'],
                        ref_case=trans[subject],ref_answer=anchor['output'],request_cases=meta['cases'],peer=byid.get(subject),
                        metrics=details[subject] if k in raw else {},logps=raw.get(k),origin=pop['capture_index'].get(k) if k in raw else None,
                        missing=why))
    assert len(rst)==520 and ok==len(keys)==(312 if lex['passed'] else 159)
    passed=bool(lex['passed'] and len(pairs)>=12 and len(pop['active_strata'])>=3 and
                stats['lower'].get('measured') and len(stats['lower']['contrasts'])==4 and all(r['passes'] for r in stats['lower']['contrasts'].values()))
    save(D/'fit.json',fits)
    write_lines(D/'pairs.jsonl',[dict(a=a,b=b,metrics=vals) for (a,b),vals in pair_data.items()])
    write_lines(D/'case_results.jsonl',rst)
    save(D/'conclusion.json',dict(passed=passed,lexical_gate=lex['passed'],forms=stats,native_hashes=ok,rows=len(rst),fit=len(fit),
         pairs=len(pairs),strata=len(pop['active_strata']),human_same=sum(source[trans[a]]['expected']==source[trans[b]]['expected'] for a,b in pairs),
         families=len(byid),model_runs=0,old_failed_frame=1))
    print('Pairs',len(pairs),'families',len(byid),'lexicons',lex['passed'],'primary',passed,flush=True)
