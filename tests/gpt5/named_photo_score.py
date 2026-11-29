from collections import Counter, defaultdict
from functools import lru_cache
import csv
import gzip
import hashlib
from itertools import combinations
from pathlib import Path
import random

from named_photo_colour import BASE, OUT, NAMES, VAW, SOURCE, read, save, lines, write_lines, file_sha
from within_class_colour import taxonomy, normalized, COLORS
from named_photo_regions import join


@lru_cache(maxsize=None)
def held(i):
    return int(hashlib.blake2s(str(i).encode()).hexdigest()[:8],16)%5 == 0


def distribution(images):
    total = Counter()
    for counts in images.values():
        size = counts.total()
        if size:
            total.update({k:v/size for k,v in counts.items()})
    if not total:
        return dict(images=0,mode=None,share=None,lead=None,mass={})
    p={c:total[c]/len(images) for c in COLORS}
    a,b=sorted(COLORS,key=lambda c:-p[c])[:2]
    return dict(images=len(images),mode=a,share=p[a],lead=p[a]-p[b],mass=p)


def stable(tr,te):
    return all(s['images']>=8 and s['share']>=.65 and s['lead']>=.20 for s in (tr,te)) and tr['mode']==te['mode']


def analyse():
    plan=read(OUT/'protocol.json')
    assert read(OUT/'registration.json')['state']=='running' and file_sha(Path(__file__))==plan['analysis']['selection']['code']
    qs=lines(OUT/'questions.jsonl')
    prior={r['case_id']:r for r in lines(NAMES/'case_results.jsonl')}
    idx,syn,canon,_=taxonomy()
    @lru_cache(maxsize=None)
    def resolve(s):
        offsets={idx.get(z) for z in s.split('|')}
        return canon.get(next(iter(offsets))) if len(offsets)==1 else None
    surfaces={resolve(q['sense']):{normalized(n) for n in [q['name'],*q['alternate']]} for q in qs}
    assert None not in surfaces and len(surfaces)==len(qs)
    target_parent={resolve(q['sense']):prior[q['case_id']]['parent'] for q in qs}
    parents=set(target_parent.values())-{None}
    siblings={s:canon.get(syn[o][1][0]) for s,o in idx.items() if len(syn[o][1])==1 and not syn[o][3] and canon.get(syn[o][1][0]) in parents}
    # VAW names can be ambiguous. Keep them in a separate, openly qualified panel.
    by_name=defaultdict(set)
    for s,ws in surfaces.items():
        for w in ws:by_name[w].add(s)
    va_ids=set();va_keys=set();va=defaultdict(list);va_frames=defaultdict(set);va_exact=defaultdict(set);boxes=defaultdict(set)
    for split in ('val','test'):
        for r in read(VAW/(split+'.json')):
            i,k=int(r['image_id']),int(r['instance_id']);va_ids.add(i);va_keys.add((i,k))
            for s in by_name[normalized(r['object_name'])]:
                boxes[i,k].add(tuple(r['instance_bbox']))
                va_frames[s].add(i);va_exact[s].add((i,k))
                pcs={c.replace('grey','gray') for c in r['positive_attributes']}&set(COLORS)
                neg={c.replace('grey','gray') for c in r['negative_attributes']}&set(COLORS)
                va[s].append(dict(split=split,image=i,instance=k,pos=sorted(pcs),neg=sorted(neg)))
    fg=defaultdict(lambda:defaultdict(Counter));training=defaultdict(lambda:defaultdict(Counter))
    self_train=defaultdict(lambda:defaultdict(Counter));global_i=set();key_counts=Counter()
    seen=defaultdict(set);examples=defaultdict(list);detail=[]
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as f:
        for n,r in enumerate(csv.DictReader(f,delimiter='\t'),1):
            if n%250000==0:print('VG photo rows',n,'/ 957685',flush=True)
            i,k=int(r['image_id']),int(r['object_id']);s=resolve(r['synsets']);global_i.add(i)
            if (i,k) in va_keys:key_counts['numeric_key_overlap']+=1
            if s not in siblings and s not in surfaces:continue
            selected=s in surfaces and bool(surfaces[s]&{normalized(w) for w in r['name'].split('|')})
            labels=sorted(set(r['basic_colors'].split('|'))&set(COLORS))
            if not labels:continue
            entry={c:1/len(labels) for c in labels}
            if selected:
                seen[s].add(i)
                if i in va_frames[s]:key_counts[s,'image',i]=1
                if (i,k) in va_exact[s]:key_counts[s,'object']+=1
                detail.append(dict(source='VG',sense=s,image=i,instance=k,colors=labels,
                    shared_image=i in va_ids,split='hold' if held(i) else 'fit'))
            if i in va_ids:continue
            if selected:fg[s][i].update(entry)
            if s in siblings and not held(i):
                training[siblings[s]][i].update(entry)
                if s in surfaces:self_train[s][i].update(entry)
    print('Checking child and parent forecasts',flush=True)
    results=[];pgroup=defaultdict(list)
    for q in qs:
        s=resolve(q['sense']);r=prior[q['case_id']];parent=r['parent']
        splits=[distribution({i:v for i,v in fg[s].items() if held(i)==is_held}) for is_held in (False,True)]
        tr,te=splits;bg={}
        if parent:
            for i,tot in training[parent].items():
                remainder=tot-self_train[s].get(i,Counter())
                if remainder.total()>1e-8:bg[i]=remainder
        base=distribution(bg)
        eligible=not q['review'] and min(tr['images'],te['images'],base['images'])>=8 and min(tr['lead'],base['lead'])>1e-8
        gain=te['mass'][tr['mode']]-te['mass'][base['mode']] if eligible else None
        if eligible:pgroup[parent].append(gain)
        vpanels={}
        for split in ('val','test'):
            img=defaultdict(Counter);records=[z for z in va[s] if z['split']==split]
            counts=Counter((z['image'],z['instance']) for z in records)
            for z in records:
                if not z['pos'] or set(z['pos'])&set(z['neg']) or counts[z['image'],z['instance']]!=1:continue
                img[z['image']].update({c:1/len(z['pos']) for c in z['pos']})
            vpanels[split]=distribution(img)|dict(records=len(records))
        for z in va[s]:detail.append(dict(source='VAW-name-only',sense=s,**z))
        s_ok=stable(tr,te);v_ok=stable(vpanels['val'],vpanels['test'])
        reasons=[reason for flag,reason in [(q['review'],q['review']),(not parent,'缺唯一直接上位类'),
            (not s_ok,'筛除共图后 VG 训练或留出图数、颜色份额或一致性未达门'),
            (not r['colour'],'缺独立强典型色调查或来源冲突'),
            (s_ok and r['colour'] and tr['mode']!=r['colour'],'实拍色与调查典型色不同')] if flag]
        results.append(dict(case_id=q['case_id'],name=q['name'],aliases=q['alternate'],synset=s,source_synset=q['sense'],offset=idx[q['sense']],parent=parent,review=q['review'],
            external=r['refs'],typical=r['colour'],old_cases=r['old_cases'],vg=splits,vaw=vpanels,vg_stable=s_ok,
            vaw_stable=v_ok,baseline=base,delta=gain,qualifies=not reasons,reasons=reasons,
            named_vg_images=len(seen[s]),removed_vg_images=len(seen[s]&va_ids),
            same_named_image=len(seen[s]&va_frames[s]),same_named_numeric_key=key_counts[s,'object'],model_measured=False))
    print('Checking original boxes on shared images',flush=True)
    regions=join(detail, va, boxes);write_lines(OUT/'regions.jsonl',regions)
    for r in results:
        rr=[v for v in regions if v['sense']==r['synset'] and v['one_to_one']]
        r['region_matches']=len(rr)
        r['region_explicit_agreement']=sum(bool(set(v['vg_colour'])&set(v['positive'])) for v in rr)
        r['region_explicit_conflict']=sum(bool(set(v['vg_colour'])&set(v['negative'])) for v in rr)
    families=defaultdict(list)
    for r in results:
        if r['qualifies']:families[r['parent']].append(r)
    pairs=[(a['case_id'],b['case_id']) for group in families.values() for a,b in combinations(group,2) if a['typical']!=b['typical']]
    gains=[sum(x)/len(x) for x in pgroup.values()];effect=sum(gains)/len(gains) if gains else None
    lo=None
    if len(gains)>=24:
        rng=random.Random(3226)
        lo=sorted(sum(rng.choices(gains,k=len(gains)))/len(gains) for _ in range(20000))[100]
    summary=dict(objects=len(qs),eligible_names=sum(not x['review'] for x in results),removed_names=sum(bool(x['review']) for x in results),
        vg_images=len(global_i),vaw_images=len(va_ids),shared_images=len(global_i&va_ids),numeric_keys=key_counts['numeric_key_overlap'],
        stable_vg=[r['case_id'] for r in results if r['vg_stable'] and not r['review']],
        stable_vaw_name=[r['case_id'] for r in results if r['vaw_stable'] and not r['review']],both_typical_photo=[r['case_id'] for r in results if r['qualifies']],
        photo_rows=sum(z['source']=='VG' for z in detail),vaw_rows=sum(z['source']!='VG' for z in detail),comparable=sum(r['delta'] is not None for r in results),
        prediction_parents=len(gains),gain=effect,lo99=lo,prediction_pass=bool(lo is not None and effect>=.05 and lo>0),pairs=pairs,
        pair_parents=len({prior[a]['parent'] for a,b in pairs}),model_runs=0,threshold=24,
        matched_regions=sum(r['region_matches'] for r in results),region_edges=len(regions),
        different_identifier=sum(r['source_synset']!=r['synset'] for r in results))
    write_lines(OUT/'cases-photos.jsonl',detail);write_lines(OUT/'case_results.jsonl',results)
    save(OUT/'conclusion.json',summary)
    print(summary,flush=True)
