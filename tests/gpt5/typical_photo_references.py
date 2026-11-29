from collections import Counter, defaultdict
from functools import lru_cache
import csv
import gzip
import re
from pathlib import Path
from typical_photo_conflict import OUT, BASE, SOURCE, SOURCES, lines, read, save, write_lines, file_sha
from named_photo_score import held, distribution, stable
from within_class_colour import COLORS,taxonomy,normalized
from real_object_color_material import OUT as CODA


def word(s):
    n=normalized(s)
    return {'schoolbus':'school bus','sportscar':'sports car'}.get(n,n)


def collect_human():
    groups=defaultdict(list)
    def add(name,source,id,c,strong,scope,raw):
        groups[word(name)].append(dict(source=source,id=str(id),colour=c,strong=bool(strong),scope=scope,raw=raw))
    for r in lines(CODA/'model-objects.jsonl'):
        if r['source']=='CoDa':
            order=sorted(range(len(COLORS)),key=lambda i:-r['label'][i]);i,j=order[:2]
            v=r['label'][i];d=v-r['label'][j]
            add(r['noun'],'CoDa',r['id'],COLORS[i],v>=.70 and d>=.20,'generic',dict(share=v,lead=d))
    for q in lines(SOURCES['human'][0]/'questions.jsonl'):
        for r in q['refs']:
            scope=r.get('scope') or ''
            generic=scope in ('','a','an','the')
            strong=(r['source']=='memory' or (r['agreement'] or 0)>=70) and not r['uncertain'] and r['label'] in COLORS
            add(r['name'],r['source'],r['index'],r['label'],strong and generic,'generic' if generic else scope,dict(agreement=r['agreement'],documented_min='8/11' if r['source']=='memory' else None,uncertain=r['uncertain']))
    for r in read(SOURCES['kim'][0]/'human-aggregate.json'):
        # Primary norm was frozen for the sighted group. Other groups remain recorded.
        modal=r['modal'][0].lower().replace('grey','gray') if len(r['modal'])==1 else None
        strong=r['group']=='S' and r['share'] is not None and r['share']>=.75 and r['named_rows']>=12 and r['n_first']>=12 and modal in COLORS
        add(r['name'],'Kim',str(r['experiment'])+'/'+r['group'],modal,strong,'generic',
            dict(group=r['group'],term_share=r['share'],answered=r['n_first'],named_rows=r['named_rows'],kind=r['kind']))
    return groups


def panels(data):
    return [distribution({i:v for i,v in data.items() if held(i)==stage}) for stage in (False,True)]


def seal():
    if (OUT/'material-seal.json').exists():raise RuntimeError('Materials already frozen')
    sel=read(OUT/'protocol.json')['analysis']['selection']
    assert all(file_sha(Path(__file__).with_name(n))==v for n,v in sel['dependencies'].items())
    assert read(OUT/'registration.json')['state']=='running'
    groups=collect_human()
    assert sorted(groups)==[q['case_id'] for q in lines(OUT/'questions.jsonl')]
    idx,syn,canon,_=taxonomy();lemmas=defaultdict(set)
    for off,(words,*_) in syn.items():
        for w in words:
            n=word(w)
            if n in groups:lemmas[n].add(off)
    needed=set().union(*lemmas.values())
    @lru_cache(maxsize=None)
    def resolve(s):
        offsets={idx.get(t) for t in s.split('|')}
        return next(iter(offsets)) if len(offsets)==1 else None
    va={int(r['image_id']) for part in ('val','test') for r in read(SOURCES['vaw'][0]/(part+'.json'))}
    photo=defaultdict(lambda:defaultdict(Counter));dictionary=defaultdict(lambda:defaultdict(Counter))
    actual=defaultdict(set);unique_images=set();excluded=set();used=Counter()
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as f:
        for n,r in enumerate(csv.DictReader(f,delimiter='\t'),1):
            if n%250000==0:print('Checking image-labelled observations',n,'/ 957685',flush=True)
            i=int(r['image_id']);unique_images.add(i)
            if i in va:excluded.add(i);continue
            off=resolve(r['synsets'])
            if not off:continue
            names={word(t) for t in r['name'].split('|')}&groups.keys()
            if off not in needed and not names:continue
            cs=r['basic_colors'].split('|');scores={c:1/len(cs) for c in cs}
            if off in needed:dictionary[off][i].update(scores)
            for name in names:
                actual[name].add(off);photo[name,off][i].update(scores)
    print('Scoring independent image splits before model access',flush=True)
    all_syn={off:panels(ims) for off,ims in dictionary.items()};out=[];candidate_photos=[]
    for name,human in sorted(groups.items()):
        colors=sorted({r['colour'] for r in human if r['strong']})
        mode=colors[0] if len(colors)==1 else None
        sourcecount=len({v['source'] for v in human if v['strong'] and v['colour']==mode})
        cue=any(t in name.replace(' ','') for t in ['green','black','white','blue','yellow','brown','pink','purple','gray','grey','golden','scarlet','violet','silver']) or bool(set(name.split())&{'orange','gold','red'})
        pi=[]
        for off in sorted(actual[name]|(lemmas[name]&dictionary.keys())):
            tr,te=panels(photo[name,off]);broad=all_syn.get(off)
            strict_photo=stable(tr,te);photo_mode=tr['mode'] if strict_photo else None
            parents=syn[off][1];parent=canon.get(parents[0]) if len(parents)==1 and not syn[off][3] else None
            conflict=bool(mode and photo_mode and mode!=photo_mode)
            any_conflict=bool(photo_mode and any(c!=photo_mode for c in colors))
            alt=bool(broad and stable(*broad) and mode and broad[0]['mode']!=mode and off in lemmas[name])
            pi.append(dict(sense=canon.get(off,off),offset=off,definition=syn[off][2],parent=parent,exact_lemma=off in lemmas[name],
                exact=[tr,te],sensitivity=broad,sensitivity_conflict=alt,photo_mode=photo_mode,conflict=conflict,any_source_conflict=any_conflict))
            if conflict:
                for i,cs in sorted(photo[name,off].items()):
                    candidate_photos.append(dict(name=name,offset=off,image=i,held=held(i),fractional_counts=dict(cs)))
        out.append(dict(case_id=name,name=name,human=human,human_mode=mode,sources=sourcecount,human_strong=colors,cue=cue,
            lexical_senses=len(lemmas[name]),photos=pi,model_measured=False))
    write_lines(OUT/'materials.jsonl',out);write_lines(OUT/'conflict-photos.jsonl',candidate_photos)
    counts=dict(names=len(out),source_entries=Counter(r['source'] for rs in groups.values() for r in rs),
        consensus=sum(bool(r['human_mode']) for r in out),strong_disagreement=sum(len(r['human_strong'])>1 for r in out),
        shared_vaw=len(excluded),total_vg_images=len(unique_images),
        stable_exact=sum(any(p['photo_mode'] for p in r['photos']) for r in out),joint_stable=sum(bool(r['human_mode']) and any(p['photo_mode'] for p in r['photos']) for r in out),
        exact=[r['name'] for r in out if any(p['conflict'] for p in r['photos'])],
        any_source=[r['name'] for r in out if any(p['any_source_conflict'] for p in r['photos'])],
        synonym=[r['name'] for r in out if any(p['sensitivity_conflict'] for p in r['photos'])])
    save(OUT/'material-seal.json',dict(sha=file_sha(OUT/'materials.jsonl'),images_sha=file_sha(OUT/'conflict-photos.jsonl'),counts=counts,access='Only source-colour reports, photography, dictionary and archived question identities. No model answers opened during selection.'))
    print(counts,flush=True)
