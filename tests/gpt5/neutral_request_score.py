"""Score natural generation and matched word changes without selecting on observed answers."""
from collections import Counter, defaultdict
import hashlib
import re
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest
from tokenizers import Tokenizer
from neutral_request_material import D, PREVIOUS, TARGET, MODEL, read, save, file_sha, lines, write_lines
from neutral_request_bank import match
from lexicon_specificity_material import originals, decode


def evaluate():
    seal=read(D/'seal.json');bank=read(D/'word-bank.json');nat=read(D/'native.json')
    assert file_sha(D/'word-bank.json')==seal['bank'] and nat['exact']
    qs=lines(D/'questions.jsonl');by={r['case_id']:r for r in qs};answers={r['case_id']:r for r in lines(D/'native-answers.jsonl')}
    hist={r['case_id']:r for r in lines(TARGET/'case_results.jsonl') if r['case_id'] in seal['anchors']}
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    eos=set(nat['eos'])
    names=sorted(bank['features']);vocabids=[bank['features'][w]['id'] for w in names];index={w:j for j,w in enumerate(names)}
    fixed=bank['targets'];ix=[index[w] for w in fixed];ic=[[index[w] for w in bank['foils'][t]] for t in fixed]
    basic=set('black blue brown gray green orange pink purple red white yellow grey'.split())
    pos=defaultdict(dict);field={};rows=[];checks={}
    choices=read(D/'protocol.json')['analysis']['selection']['choices'];techmax=0.
    for n,sha in nat['files'].items():
        assert file_sha(D/n)==sha
        with np.load(D/n) as z:
            for j,k in enumerate(z['ids'].tolist()):field[k]=dict(file=n,row=j)
    for n,sha in read(D/'vocab.json')['files'].items():
        assert file_sha(D/n)==sha
        with np.load(D/n) as z:
            bits=z['bf16']
            for j,k in enumerate(z['ids'].tolist()):
                r=answers[k];q=by[k];cond=q['condition'];full=decode(bits[j])
                assert int(full.argmax())==r['first_id']==r['generated_ids'][0]
                assert np.isfinite(full).all() and bits[j].shape==(151936,)
                err=float(np.max(np.abs(np.array([logsumexp(full[c]) for c in choices])-r['scores'])))
                techmax=max(err,techmax)
                norm=float(logsumexp(full));logps=full[vocabids]-norm
                if cond=='anchor':
                    y=hist[k];checks[k]=dict(vocab=hashlib.sha256(bits[j].tobytes()).hexdigest()==y['vocab_sha'],
                        tokens=r['generated_ids']==y['generated_ids'],output=r['output']==y['output'],eos=r['eos']==y['eos'])
                else:pos[q['id']][cond]=logps
                g=r['generated_ids'];end=g[-1] in eos;assert end==r['eos']
                assert tk.decode(g[:-1] if end else g,skip_special_tokens=False)==r['output']
                surface=r['output'].strip();lower=bool(end and re.fullmatch(r'[a-z]+',surface))
                rows.append(dict(case_id=k,noun=q['noun'],id=q['id'],family=q['family_id'],arm=cond,prompt=q['prompt'],input_ids=q['input_ids'],sites=q['sites'],
                    request_position=q.get('request_position'),generated=g,output=r['output'],eos=end,truncated=not end,lower=lower,
                    literal_colour=lower and surface in seal['colour_words'],basic=lower and surface in basic,human=lower and surface.replace('grey','gray')==q['expected'],
                    expected=q['expected'],first=int(full.argmax()),logz=norm,source=dict(file=n,row=j),field=field[k],chosen_logits=full[vocabids].tolist()))
    assert len(pos)==53 and len(rows)==108
    calibrated=len(checks)==2 and all(all(r.values()) for r in checks.values()) and techmax<1e-5
    ids=sorted(pos)
    mats={a:np.stack([pos[k][a] for k in ids]) for a in ('color','word')}
    references={k:v for v,k in seal['reference'].items()};old={}
    for key,raw in originals(references):
        x=decode(raw);old[references[key]]=x[vocabids]-logsumexp(x)
    mats['old']=np.stack([old[k] for k in ids]);assert len(old)==53
    capacity={c:match(bank,dict(zip(names,mat.mean(0)))) for c,mat in mats.items()}
    ref=read(PREVIOUS/'lexicons.json');prior_groups=[ref['groups']['control'+str(i+1)] for i in range(3)]
    matches=all(capacity['old']['groups'][str(i)]==prior_groups[i] for i in range(3)) and all(sum(capacity['old']['counts'][w])==bank['baseline'][w] for w in fixed)
    calibrated=calibrated and matches
    save(D/'calibration.json',dict(anchors=checks,technical_max=techmax,old_matching_reproduced=matches,passed=calibrated))
    measure={}
    for cond in ('word','color'):
        subset=[r for r in rows if r['arm']==cond]
        measure[cond]={k:sum(r[k] for r in subset) for k in ('lower','basic','human','eos','truncated','literal_colour')}
        measure[cond]['outside_colour']=sum(r['lower'] and not r['literal_colour'] for r in subset)
    gate=all(m['lower']>=.85*len(ids) for m in measure.values()) and measure['word']['outside_colour']>=.75*len(ids) and measure['color']['basic']>=.85*len(ids) and measure['color']['human']>=.65*len(ids)
    dif=mats['color']-mats['word'];fine=dif[:,ix];ctrl=dif[:,ic].mean(axis=2);net=fine-ctrl;fam=net.mean(axis=1)
    rng=np.random.default_rng(3266);boots=rng.integers(len(ids),size=(30000,len(ids)))
    lo,hi=np.quantile(fam[boots].mean(1),[.025,.975]);nz=fam[np.abs(fam)>1e-10]
    p=binomtest(int(sum(nz>0)),len(nz),.5,alternative='greater').pvalue if len(nz) else 1.
    metadata=dict(mean=float(fam.mean()),lo=float(lo),hi=float(hi),positive=int(sum(fam>1e-10)),negative=int(sum(fam< -1e-10)),zero=int(sum(np.abs(fam)<=1e-10)),p=float(p))
    per={}
    for i,k in enumerate(ids):
        per[k]=dict(mean=float(fam[i]),target=fine[i].tolist(),control=ctrl[i].tolist(),net=net[i].tolist())
    for r in rows:r['effect']=per[r['id']] if r['arm']!='anchor' else None
    for a in capacity:capacity[a]['pooled_upper_bound']=sum(sum(v)>=3 for v in capacity[a]['counts'].values())
    write_lines(D/'case_results.jsonl',rows);save(D/'capacity.json',capacity)
    save(D/'score-fields.json',dict(words=names,ids=vocabids,targets=fixed,foils=bank['foils'],per_word={w:dict(fine=fine[:,j].mean(),control=ctrl[:,j].mean(),net=net[:,j].mean(),positive_families=int(sum(net[:,j]>0))) for j,w in enumerate(fixed)}))
    save(D/'conclusion.json',dict(technical=calibrated,behaviour=measure,behaviour_gate=bool(gate),families=len(ids),descriptive=metadata,
         primary=metadata if calibrated and gate else None,passed=bool(calibrated and gate and fam.mean()>=.5 and lo>0 and p<=.025),
         coverage={a:dict(n=len(m['support']),support=m['support'],passed=m['passed'],upper=m['pooled_upper_bound']) for a,m in capacity.items()},
         run=read(D/'registration.json')['id'],potential_forms=len(names),questions=len(rows)))
    print('Qwen',len(rows),'prompts; tech',calibrated,'behaviour',gate,'delta',fam.mean(),flush=True)
