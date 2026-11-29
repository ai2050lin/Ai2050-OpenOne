from collections import Counter, defaultdict
import csv
import hashlib
import random
import re
from typical_photo_conflict import OUT,SOURCES,read,save,lines,write_lines,digest,file_sha
from typical_photo_references import word
from unaided_colour_answer_parser import interpret


def nei_capacity(rows):
    src=read(OUT/'nei-source.json')
    if src.get('available') is False:return dict(available=False,reason=src['system_https'])
    cached=OUT/'local-nei-labels.txt'
    assert file_sha(cached)==src['table_sha']
    by_name=defaultdict(set);phrases=defaultdict(set);images=set();unequal=0
    with cached.open(encoding='ascii',newline='') as f:
        rd=csv.reader(f,skipinitialspace=True);assert [x.strip() for x in next(rd)]==['imagename','maskname','label','group']
        for image,mask,label,_ in rd:
            if image in images:raise ValueError('Duplicated NEI image name')
            images.add(image)
            if image.rsplit('.',1)[0]!=mask.rsplit('.',1)[0]:unequal+=1
            name=word(label);by_name[name].add(image)
            # Longest complete noun in the existing reference table can be multiword.
            ts=name.split()
            for i in range(len(ts)):
                for j in range(i+1,len(ts)+1):
                    phrases[' '.join(ts[i:j])].add(image)
    def split(ims):
        n=sum(int(hashlib.blake2s(i.encode()).hexdigest()[:8],16)%5==0 for i in ims)
        return [len(ims)-n,n]
    records={r['name']:dict(exact=split(by_name[r['name']]),in_label=split(phrases[r['name']])) for r in rows}
    qualifying=[r['name'] for r in rows if r['human_mode'] and not r['cue'] and min(records[r['name']]['exact'])>=8]
    optimistic=[r['name'] for r in rows if r['human_mode'] and min(records[r['name']]['in_label'])>=8]
    return dict(available=True,images=len(images),labels=len(by_name.keys()-{k for k,v in by_name.items() if not v}),mask_stem_difference=unequal,
                named_with_min_images=qualifying,phrase_upper=optimistic,records=records,
                scope='Possible support only. No images, body parts, pixel colours or perception reports measured. Source duplicates across image collections unresolved.')


def decide():
    seal=read(OUT/'material-seal.json');assert file_sha(OUT/'materials.jsonl')==seal['sha']
    external=lines(OUT/'materials.jsonl');approval=read(OUT/'scope-review.json')
    assert approval['material_sha']==seal['sha']
    reviews={(v['name'],v['offset']):v for v in approval['reviews']}
    assert set(reviews)=={(r['name'],p['offset']) for r in external for p in r['photos'] if p['conflict']}
    pool=defaultdict(list)
    for r in external:
        for p in r['photos']:
            if p['conflict']:
                p['review']=reviews[r['name'],p['offset']]
                if p['review']['admitted']:
                    assert not r['cue'] and p['exact_lemma'] and p['parent']
                    pool[p['parent']].append((r,p))
    picked=[min(li,key=lambda rp:(-rp[0]['sources'],digest(['typical-photo-v1',rp[0]['name']]))) for li in pool.values()]
    n=len(picked);effects={};outcomes=[]
    # Case outcomes are opened for scoring only if the headline material gate passed.
    if n>=24:
        native=SOURCES['native'][0]
        eligible={r['name']:(r,p) for r,p in picked}
        qs={q['case_id']:q for q in lines(native/'questions.jsonl') if word(q['noun']) in eligible}
        seen=set();values=defaultdict(dict)
        for record in lines(native/'case_results.jsonl'):
            if record['case_id'] not in qs:continue
            q=qs[record['case_id']]
            if q['prompt'] in seen:continue
            seen.add(q['prompt'])
            name=word(q['noun']);r,p=eligible[name];f=str(record['frame'])
            parsed=interpret(record['output'],record['eos'],q['noun'],'color')
            label=parsed['value'];sign=int(label==r['human_mode'])-int(label==p['photo_mode'])
            outcomes.append(dict(case_id=record['case_id'],name=name,frame=f,answer=record['output'],eos=record['eos'],
                parsed=parsed,human=r['human_mode'],photo=p['photo_mode'],score=sign))
            values[name][f]=sign
        names=[k for k,v in values.items() if set(v)=={'0','1'}]
        for f in ('0','1'):
            vals=[values[k][f] for k in names]
            effect=sum(vals)/len(vals) if vals else None;interval=None
            if len(vals)>=24:
                rnd=random.Random(3227);boot=sorted(sum(rnd.choices(vals,k=len(vals)))/len(vals) for _ in range(10000))
                interval=[boot[50],boot[9950]]
            effects[f]=dict(paired_names=len(names),delta=effect,ci99=interval)
    nei=nei_capacity(external);save(OUT/'nei-capacity.json',nei)
    for r in external:r['nei']=nei.get('records',{}).get(r['name'])
    write_lines(OUT/'case_results.jsonl',external)
    save(OUT/'decision.json',dict(families=n,selected=[dict(name=r['name'],offset=p['offset'],parent=p['parent']) for r,p in picked],
        answers_compared=outcomes,per_frame=effects,entered=n>=24,material_sha=seal['sha']))
    counts=seal['counts']
    passed=False
    if effects and all(e['ci99'] and abs(e['delta'])>=.15 and (e['ci99'][0]>0 or e['ci99'][1]<0) for e in effects.values()):
        passed=effects['0']['delta']*effects['1']['delta']>0
    save(OUT/'conclusion.json',dict(names=counts['names'],consensus=counts['consensus'],joint_stable=counts['joint_stable'],
        prior_conflict=counts['strong_disagreement'],lexical_conflicts=len(counts['exact']),synonym_sensitivity=len(counts['synonym']),
        any_source_upper=len(counts['any_source']),admitted_families=n,required=24,answers_compared=len(outcomes),directions_pass=passed,
        groups=effects,nei_exact=len(nei.get('named_with_min_images',[])),nei_phrase=len(nei.get('phrase_upper',[])),new_qwen=0))
    print(read(OUT/'conclusion.json'),flush=True)
