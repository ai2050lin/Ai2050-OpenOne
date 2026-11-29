"""Select non-colour words using WordNet, actual tokenization and discovery reference scores."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import re
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from tokenizers import Tokenizer

from lexicon_specificity_history import D, PREVIOUS, REQUEST, TARGET, read, save, file_sha
from unaided_colour_memory import MODEL, WORDNET, WN_SHA, lines

COLOR_LANGUAGE = re.compile(r'\b(colou?rs?|colou?red|colou?ring|colou?rful|hues?|chromatic|achromatic|pigments?|tints?|dyes?|dyeing|shades?|rainbow|black|blue|brown|gr[ae]y|green|orange|pink|purple|red|white|yellow|scarlet|crimson|violet|magenta|beige|indigo)\b',re.I)


def decode(bits):
    return (bits.astype('uint32')<<16).view('float32').astype('float64')


def originals(keys):
    cap=read(TARGET/'capture.json')
    assert cap['passed']
    groups=defaultdict(list)
    for key in keys:
        p=cap['index'][key]
        groups[p['file']].append((key,p['row']))
    for name, rows in groups.items():
        with np.load(TARGET/name) as z:
            ids=z['ids'].tolist()
            bits=z['first']
            for key,j in rows:
                assert ids[j]==key and bits[j].shape==(151936,) and bits.dtype==np.uint16
                yield key,bits[j]


def senses():
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    entries=defaultdict(lambda:dict(n=0,a=0,v=0,denied=False,nouns=[],common=False))
    with ZipFile(WORDNET/'wordnet.zip') as z:
        for tag,bank in [('n','noun'),('a','adj'),('v','verb')]:
            for line in z.read('wordnet/data.'+bank).decode('ascii').splitlines():
                if not line or line.startswith(' '):
                    continue
                support,gloss=line.split('|',1)
                parts=support.split()
                lemmas=parts[4:4+2*int(parts[3],16):2]
                names={re.sub(r'\((?:a|p|ip)\)$','',w).lower() for w in lemmas}
                banned=bool(COLOR_LANGUAGE.search(gloss) or any(COLOR_LANGUAGE.fullmatch(w) for w in names))
                for word in names:
                    if re.fullmatch('[a-z]{2,8}',word):
                        rec=entries[word]
                        rec[tag]+=1
                        rec['denied']|=banned
                        if tag=='n':
                            rec['nouns'].append(dict(offset=parts[0],gloss=gloss.strip()))
                            rec['common']|=word in lemmas
    return entries


def bin_noun(n):
    return 1 if n==1 else 2 if n<=3 else 4


def discovery():
    spec=read(D/'population.json')
    targets=spec['words']
    qs=lines(TARGET/'questions.jsonl')
    train=[q['case_id'] for q in qs if q['panel']=='reference' and spec['table'][q['id']]['fit']]
    assert len(train)==53
    totals=np.zeros(151936)
    for _,bits in originals(train):
        a=decode(bits)
        totals+=a-logsumexp(a)
    totals/=len(train)
    dictionary=senses()
    exclusions=set(targets)|set(read(REQUEST/'lexicon.json')['basic'])
    exclusions.update(e['word'] for e in read(REQUEST/'lexicon.json')['excluded'])
    for q in qs:
        exclusions.update(re.findall('[a-z]+',q['prompt'].lower()))
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    pool=[w for w,r in dictionary.items() if r['common'] and w not in exclusions and not r['denied']]
    words=targets+sorted(pool)
    # Include the exact prompt boundary that precedes the answer.
    prefix=qs[0]['actual_input']
    prefix_ids=qs[0]['input_ids']
    assert tk.encode(prefix,add_special_tokens=False).ids==prefix_ids
    def encoded(w):
        if prefix.endswith('\n'):
            # Qwen's pretokenizer keeps the last newline separate, verified for selected words on every prefix below.
            ids=tk.encode(w,add_special_tokens=False).ids
        else:
            ids=tk.encode(prefix+w,add_special_tokens=False).ids[len(prefix_ids):]
        return ids
    feat={}
    for word in words:
        lo,ti=encoded(word),encoded(word.title())
        if len(lo)!=1 or len(ti) not in (1,2):
            continue
        rec=dictionary[word]
        feat[word]=dict(word=word,id=lo[0],upper=ti,n=rec['n'],a=bool(rec['a']),v=bool(rec['v']),
                        reference_logp=float(totals[lo[0]]),bucket=int(hashlib.sha256(word.encode()).hexdigest()[:8],16)%3)
    assert all(w in feat for w in targets)
    orig=read(TARGET/'material.json')['sequences']
    for i,w in enumerate(targets):
        assert [feat[w]['id']]==orig['lower'][i] and feat[w]['upper']==orig['title'][i]
    selected={'fine':targets}
    audit={}
    for bucket in range(3):
        label='control'+str(bucket+1)
        candidates=sorted(w for w in pool if w in feat and feat[w]['bucket']==bucket)
        cost=np.full((len(targets),len(candidates)),1.e6)
        counts={}
        for i,w in enumerate(targets):
            a=feat[w]
            for j,k in enumerate(candidates):
                b=feat[k]
                if (abs(len(w)-len(k))>1 or len(a['upper'])!=len(b['upper']) or a['a']!=b['a']
                        or bin_noun(a['n'])!=bin_noun(b['n'])):
                    continue
                gap=abs(a['reference_logp']-b['reference_logp'])
                if gap<=2.25:
                    cost[i,j]=gap+.15*abs(len(w)-len(k))+.1*(a['v']!=b['v'])
            counts[w]=int(np.count_nonzero(cost[i]<1.e6))
        row,col=linear_sum_assignment(cost)
        matched=[candidates[j] if cost[i,j]<1.e6 else None for i,j in zip(row,col)]
        gaps=[abs(feat[t]['reference_logp']-feat[w]['reference_logp']) for t,w in zip(targets,matched) if w]
        audit[label]=dict(eligible=counts,matched=len(gaps),mean_gap=float(np.mean(gaps)) if gaps else None,max_gap=max(gaps,default=None))
        selected[label]=matched
    used=sorted({w for group in selected.values() for w in group if w})
    for q in qs:
        for w in used:
            for surface,expected in ((w,[feat[w]['id']]),(w.title(),feat[w]['upper'])):
                assert tk.encode(q['actual_input']+surface,add_special_tokens=False).ids==q['input_ids']+expected,(q['case_id'],w)
    support=[i for i in range(len(targets)) if all(g[i] for g in selected.values())]
    passed=len(support)>=12 and all(np.mean([abs(feat[targets[i]]['reference_logp']-feat[g[i]]['reference_logp']) for i in support])<=1.25 for g in selected.values())
    selected_features={w:feat[w]|dict(noun_senses=dictionary[w]['nouns']) for w in used}
    save(D/'lexicons.json',dict(groups=selected,features=selected_features,support=support,audit=audit,passed=passed,wordnet_sha=WN_SHA,
                               fit_ref=train,verified_prefixes=len(qs),n_pool=len(pool),tokenizer_sha=file_sha(MODEL/'tokenizer.json')))
    print('Vocabulary material gate',passed,audit,flush=True)
