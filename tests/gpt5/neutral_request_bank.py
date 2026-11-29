"""Keep the previous dictionary and all matching rules fixed across request conditions."""
from collections import defaultdict
import hashlib
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer

from neutral_request_material import D, PREVIOUS, TARGET, REQUEST, MODEL, read, save, file_sha, lines
from lexicon_specificity_material import senses, bin_noun


def build_bank():
    qs=lines(TARGET/'questions.jsonl');targets=read(PREVIOUS/'population.json')['words']
    lex=read(REQUEST/'lexicon.json');forbid=set(targets)|set(lex['basic'])
    forbid.update(r['word'] for r in lex['excluded'])
    for q in qs:forbid.update(re.findall('[a-z]+',q['prompt'].lower()))
    syn=senses();tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    pool=sorted(w for w,r in syn.items() if r['common'] and not r['denied'] and w not in forbid)
    assert len(pool)==read(PREVIOUS/'lexicons.json')['n_pool']
    features={}
    for w in targets+pool:
        lo=tk.encode(w,add_special_tokens=False).ids;up=tk.encode(w.title(),add_special_tokens=False).ids
        if len(lo)!=1 or len(up) not in (1,2):continue
        r=syn[w]
        features[w]=dict(id=lo[0],upper=up,n=r['n'],a=bool(r['a']),v=bool(r['v']),
                         pool=int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%3)
    old=read(PREVIOUS/'match-audit.json')['words']
    structural={};foils={}
    for w in targets:
        t=features[w];names=sorted(v for v,u in features.items() if v not in targets and abs(len(w)-len(v))<=1 and
                                   len(t['upper'])==len(u['upper']) and t['a']==u['a'] and bin_noun(t['n'])==bin_noun(u['n']))
        assert len(names)==old[w]['pos_count']
        structural[w]=names;foils[w]=[r[1] for r in old[w]['nearest']]
        assert len(foils[w])==3 and set(foils[w])<=set(names)
    needed=set(targets)|set().union(*map(set,structural.values()))
    # Exclude any boundary-dependent tokenization before the model sees a new question.
    questions=lines(D/'candidate-questions.jsonl')
    # All prompts have the same chat suffix, check the entire selected token inventory in each distinct prefix tail.
    prefix=questions[0]['actual_input'];ep=questions[0]['input_ids']
    for w in needed:
        assert tk.encode(prefix+w,add_special_tokens=False).ids==ep+[features[w]['id']]
    for q in questions:
        assert q['actual_input'].endswith(prefix[-20:]) and q['input_ids'][-6:]==ep[-6:]
        for w in set(targets)|set(sum(foils.values(),[])):
            assert tk.encode(q['actual_input']+w,add_special_tokens=False).ids==q['input_ids']+[features[w]['id']]
    save(D/'word-bank.json',dict(targets=targets,pool_size=len(pool),features={w:features[w] for w in sorted(needed)},
                                 structural=structural,foils=foils,baseline={w:old[w]['freq_count'] for w in targets}))


def match(bank,mean):
    target=bank['targets'];f=bank['features'];outputs={};counts=defaultdict(list);costs={}
    for b in range(3):
        names=sorted({v for n in bank['structural'].values() for v in n if f[v]['pool']==b})
        index={v:i for i,v in enumerate(names)}
        cost=np.full((len(target),len(names)),1e6)
        for i,w in enumerate(target):
            for v in bank['structural'][w]:
                if v not in index:continue
                gap=abs(mean[w]-mean[v])
                if gap<=2.25:cost[i,index[v]]=gap+.15*abs(len(w)-len(v))+.1*(f[w]['v']!=f[v]['v'])
            counts[w].append(int(sum(cost[i]<1e6)))
        ri,ci=linear_sum_assignment(cost)
        outputs[str(b)]=[names[j] if cost[i,j]<1e6 else None for i,j in zip(ri,ci)]
    support=[i for i,w in enumerate(target) if all(v[i] for v in outputs.values())]
    for b,g in outputs.items():
        costs[b]=float(np.mean([abs(mean[target[i]]-mean[g[i]]) for i in support])) if support else None
    return dict(groups=outputs,counts=dict(counts),support=[target[i] for i in support],costs=costs,
                passed=len(support)>=12 and all(c is not None and c<=1.25 for c in costs.values()))
