"""Score complete answers while retaining partial shade descriptions and invalid outputs."""
from pathlib import Path
import re
import shutil
import numpy as np
from pool_set_colour import ROOT, MODEL, POSITIONS, REGULAR, TV, NUMBERS, read, save, lines, write_lines, file_sha
from unaided_pear_score import fp

LEXICON={word:word for word in (*REGULAR,*TV,'brown','black','white','gray')}
LEXICON.update({'violet':'purple','dark purple':'purple','deep purple':'purple','dark violet':'purple',
    'dark blue':'blue','deep blue':'blue','dark green':'green','deep green':'green',
    'burgundy':'maroon','pale brown':'light brown','tan':'light brown','grey':'gray'})
NEAR={'brown':{'maroon','light brown'},'dark red':{'maroon'},'reddish brown':{'maroon'},
      'dark brown':{'maroon'},'red brown':{'maroon'},'purple red':{'maroon'},'light purple':{'purple'}}

def parse(raw):
    word=' '.join(raw.strip().casefold().strip(' .!\t\r\n').replace('-',' ').split())
    return LEXICON.get(word),word

def evaluate(qs,rows):
    by={r['case_id']:r for r in rows}
    pairs=[];frames=[]
    for f in (1,2):
        def get(e,n):return by[f'{e}/{n}/f{f}']
        counts={e:[0,0] for e in ('brand','generic','edition')}
        for group in range(1,8):
            hits=[]
            for n in (group,group+8):
                ref=[REGULAR[group-1],TV[group-1]]
                results=[get(e,n) for e in ('regular','tv')]
                hits.append(all(r['hit'] for r in results))
                for j,edition in enumerate(('regular','tv')):
                    for k in counts:
                        r=get(edition,'unspecified') if k=='edition' else get(k,n)
                        measurable=r['eos'] and r['label'] is not None
                        counts[k][0]+=int(measurable and r['label']==ref[j]);counts[k][1]+=int(not measurable)
                pairs.append(dict(frame=f,group=group,number=n,expected=ref,raw=[r['output'] for r in results],
                    labels=[r['label'] for r in results],hit=hits[-1],switch=ref[0]!=ref[1]))
        sample=[r for r in pairs if r['frame']==f]
        full=sum(sum(bool(get(e,n)['hit']) for e in ('regular','tv')) for n in NUMBERS)
        controls={k:dict(hits=v[0],missing=v[1],upper_including_missing=min(sum(v),4 if k=='edition' else 24)) for k,v in counts.items()}
        fixed=[24,4] # endpoints in each frame, including two equivalent printed numbers per group
        frames.append(dict(frame=f,full=full,denominator=28,controls=controls,fixed_number_edition_bounds=fixed,
            change_groups=sum(all(r['hit'] for r in sample if r['group']==g) for g in (4,7)),
            retain_groups=sum(all(r['hit'] for r in sample if r['group']==g) for g in (1,2,3,5,6)),
            passed=all(r['hit'] for r in sample) and full>max(fixed+[v['upper_including_missing'] for v in controls.values()])))
    return dict(pairs=pairs,frames=frames,behaviour_passed=all(f['passed'] for f in frames),independent_systems=1,interventions=0)

def score(w,plan):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');answers={r['case_id']:r for r in lines(w/'native-answers.jsonl')}
    meta=read(w/'native.json');assert meta['positions']==POSITIONS
    by={q['case_id']:q for q in qs};results={}
    for name,sha in meta['files'].items():
        assert file_sha(w/name)==sha
        with np.load(w/name,allow_pickle=False) as arr:
            for i,key in enumerate(arr['ids'].tolist()):
                q=by[key];a=answers[key];ids=a['generated_ids'];ended=a['eos']
                assert key not in results and tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
                assert ended==(ids[-1] in meta['eos']) and tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False)==a['output']
                logits=fp(arr['logits'][i]);assert len(logits)==151936 and np.isfinite(logits).all() and int(logits.argmax())==ids[0]
                z=(fp(arr['before20'][i])+fp(arr['write20'][i])).view(np.uint32)
                assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),arr['after20'][i])
                label,word=parse(a['output']);expected=q['expected']
                hit=bool(ended and label in expected) if expected else None
                status=('control' if not expected else 'truncated' if not ended else 'hit' if hit else 'partial' if set(expected)&NEAR.get(word,set()) else 'unmapped' if label is None else 'different')
                results[key]={k:q[k] for k in ('case_id','edition','number','group','frame','stage','expected','sites')}|a|dict(label=label,hit=hit,status=status,file=name,row=i)
    assert set(results)==set(by)==set(answers)
    rows=[results[q['case_id']] for q in qs];write_lines(w/'case_results.jsonl',rows)
    save(w/'conclusion.json',evaluate(qs,rows)|dict(new=len(qs),ended=sum(r['eos'] for r in rows)))
    save(w/'validation.json',dict(argmax=len(qs),coordinates=len(qs)*4*5120,site_labels=POSITIONS,missing='No per-head fields, G/U or later generation states in this acquisition.'))
    roles={n:'native_field' for n in meta['files']}
    for n in ('history.json','material.json','registration.json','preflight.json','native.json'):roles[n]='reproducibility'
    for n in ('native-answers.jsonl','validation.json'):roles[n]='evidence'
    for path in plan['analysis']['selection']['deps']:
        src=ROOT/path;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
