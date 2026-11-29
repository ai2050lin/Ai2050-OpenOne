"""Evaluate a fixed change of word inventory with the original 3265 estimator and family units."""
import hashlib
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from neutral_lexicon_transfer_material import D, PREVIOUS, TARGET, read, save, file_sha, lines
from lexicon_specificity_material import originals, decode
from lexicon_specificity_score import GROUPS, centered, standardized
from unaided_colour_memory import write_lines


def collect():
    p=read(D/'seal.json');spec=read(D/'lexicons.json');pop=read(PREVIOUS/'population.json')
    assert file_sha(D/'lexicons.json')==p['lexicons'] and file_sha(PREVIOUS/'population.json')==p['population']
    subjects=sorted(pop['table']);groups=spec['groups'];qs=lines(TARGET/'questions.jsonl')
    words=sorted(spec['features']);lo=np.array([spec['features'][w]['id'] for w in words])
    hi=[spec['features'][w]['upper'] for w in words];ti=[j for j,seq in enumerate(hi) if len(seq)==1]
    old={r['case_id']:r for r in lines(TARGET/'case_results.jsonl')}
    source_order=read(TARGET/'material.json')['words']
    data={};bits_low=[];bits_high=[];keys=[]
    for key,bits in originals([q['case_id'] for q in qs]):
        x=decode(bits);r=old[key];lz=float(logsumexp(x))
        assert hashlib.sha256(bits.tobytes()).hexdigest()==r['vocab_sha'] and int(x.argmax())==r['first']==r['generated_ids'][0]
        assert abs(lz-r['first_logz'])<1e-12
        one=bits[lo].copy();title=bits[[hi[i][0] for i in ti]].copy()
        high=[None]*len(words)
        for i,value in zip(ti,decode(title)-lz):high[i]=float(value)
        low=(decode(one)-lz).tolist()
        for w in groups['fine']:
            assert abs(low[words.index(w)]-r['scores']['lower'][source_order.index(w)])<1e-12
        data[key]=dict(lower=low,title=high)
        keys.append(key);bits_low.append(one);bits_high.append(title)
    assert len(data)==len(qs)==312
    np.savez_compressed(D/'word-field.npz',cases=keys,words=words,lower=np.stack(bits_low),title=np.stack(bits_high),title_indices=ti)
    fit=[i for i,k in enumerate(subjects) if pop['table'][k]['fit']]
    refs={q['id']:q['case_id'] for q in qs if q['panel']=='reference'}
    cases={k:dict(ref=refs[k],**pop['table'][k]['cases']) for k in subjects}
    index={k:i for i,k in enumerate(subjects)}
    details={k:{} for k in subjects};pairs=pop['pairs'];pairrows=[]
    for a,b in pairs:
        ta,tb=(pop['table'][k] for k in (a,b))
        assert a!=b and ta['category']==tb['category'] and ta['site'][-1]==tb['site'][-1] and ta['end_token']==tb['end_token']
        pairrows.append(dict(a=a,b=b,names=[ta['noun'],tb['noun']],category=ta['category'],position=ta['site'][-1],token=ta['end_token'],
                             same_basic=old[refs[a]]['expected']==old[refs[b]]['expected'],metrics={}))
    boot=np.random.default_rng(3265).integers(len(pairs),size=(30000,len(pairs)))
    report={};params={}
    for form,targets in [('lower',groups['fine']),('title',p['title'])]:
        support=[groups['fine'].index(w) for w in targets];gains={};params[form]={}
        for g in GROUPS:
            wgroup=[groups[g][j] for j in support];js=[words.index(w) for w in wgroup]
            def matrix(arm):
                return np.array([[data[cases[k][arm]][form][j] for j in js] for k in subjects],dtype=np.float64)
            c,s,r=[matrix(a) for a in ('color','shape','ref')]
            x,fx=standardized(centered(c-s),fit);y,fy=standardized(centered(r),fit)
            params[form][g]=dict(words=wgroup,request=fx,reference=fy);gains[g]=[]
            for pair in pairrows:
                a,b=pair['a'],pair['b'];advantages=[]
                for k,peer in ((a,b),(b,a)):
                    i=index[k];j=index[peer];own=float(x[i]@y[i]);wrong=float(x[i]@y[j]);diff=own-wrong
                    contributions=x[i]*(y[i]-y[j])
                    assert abs(contributions.sum()-diff)<1e-12
                    details[k].setdefault(form,{})[g]=dict(words=wgroup,own=own,wrong=wrong,gain=diff,peer=peer,
                        request=x[i].tolist(),reference=y[i].tolist(),peer_reference=y[j].tolist(),word_contributions=contributions.tolist())
                    advantages.append(diff)
                pairgain=float(np.mean(advantages));pair.setdefault('metrics',{}).setdefault(form,{})[g]=pairgain;gains[g].append(pairgain)
        contrasts={};fine=np.array(gains['fine'])
        for g in GROUPS:
            diff=fine if g=='fine' else fine-np.array(gains[g])
            ci=np.quantile(diff[boot].mean(1),[.025/4,1-.025/4]);nz=diff[np.abs(diff)>1e-10];pos=int(sum(nz>0))
            pv=float(binomtest(pos,len(nz),.5,alternative='greater').pvalue) if len(nz) else 1.
            contrasts[g]=dict(mean=float(diff.mean()),low=float(ci[0]),high=float(ci[1]),positive=pos,n=len(nz),p=pv,
                              passed=bool(diff.mean()>=.05 and ci[0]>0 and pv<=.0125))
        report[form]=dict(words=targets,mean_gain={g:float(np.mean(v)) for g,v in gains.items()},contrasts=contrasts)
    records=[]
    # 104 reference + both attributes x both frames. Reuse previous case identity and output, never its old empty effects.
    for r in lines(PREVIOUS/'case_results.jsonl'):
        k=r['id'];key=r['case_id']
        t=pop['table'][k];src=old[key];g=details[k] if key in data else {}
        assert r['input_ids']==src['input_ids'] and r['output']==src['output'] and r['generated']==src['generated_ids']
        if key not in data:reason='旧长问法行为门未通过，未采该题完整词表'
        elif t['fit']:reason='发现家族，只用于校准'
        elif not t['held']:reason='父研究的复核资格未通过'
        elif not g:reason='同类别同答前词位分层落单，缺独立物对'
        else:reason=None
        row={f:r[f] for f in ('case_id','id','noun','family','panel','arm','frame','prompt','input_ids','generated','output','eos','sites','human_reference','ref_case','request_cases')}
        row.update(logps=data.get(key),origin=pop['capture_index'].get(key) if key in data else None,peer=r['peer'],
                   metrics=g,missing=reason,first=src['first'],first_text=src['first_text'],ref_answer=old[refs[k]]['output'])
        records.append(row)
    assert len(pairrows)==21 and sum(r['same_basic'] for r in pairrows)==5 and len(records)==520
    write_lines(D/'pairs.jsonl',pairrows);write_lines(D/'case_results.jsonl',records);save(D/'fit.json',params)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],forms=report,passed=all(v['passed'] for v in report['lower']['contrasts'].values()),
        rows=len(records),fields=len(data),fit=len(fit),pairs=len(pairs),families=2*len(pairs),same_basic=5,strata=len(pop['active_strata']),
        exposed_original_families=True,old_failed_frame=1,model_forwards=0))
    print('Sealed 13/39 word transfer; 312 full fields, 21 non-overlapping pairs. Four pass checks:',
          [v['passed'] for v in report['lower']['contrasts'].values()],flush=True)
